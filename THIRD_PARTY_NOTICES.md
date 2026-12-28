# Third-party notices

Atomiverse is distributed under GPL-2.0-only (`LICENSE`). The files listed
below contain code, tables or constants that are derived from the programs named
here, or were written with the named source file as the reference. This file is
the one place that carries their copyright notices, licence notices and
attribution; the sources themselves do not repeat them. It is distributed with
every copy of the sources and of the Python package.

Atomiverse changed the files it derived: they are not the original programs, and
their authors do not endorse or support Atomiverse.

How to read a section:

- The table has one row per file of this repository. *Relation*, *source*,
  *version* and *licence* repeat what the comments of that file said when its
  notices were moved here (commit `9eaf215ed636`). "not stated" means that the comments
  did not say. A relation such as "follows", "reference" or "cites" does not
  claim that the file is free of derived code.
- "was" gives the path of a file that has been renamed since that commit.
- *Notices* gives the numbers of the texts below the table. They are the original
  comments, word for word, without the comment markers.
- The licence texts are at the end of this file.

## Programs

- LAMMPS: 159 files
- PySCF: 101 files
- libcint: 18 files
- simple-dftd3: 7 files
- mctc-lib: 4 files
- dftd4 and multicharge: 2 files
- tblite: 6 files
- xtb: 7 files
- CP2K: 29 files
- Quantum ESPRESSO: 29 files
- Libxc: 13 files
- MOPAC: 13 files
- DFTB.org parameter sets and DFTB+: 12 files
- OpenMM: 10 files
- OpenBLAS: 1 files
- GNU C Library: 1 files
- Sun Microsystems fdlibm (FreeBSD msun, Rust libm): 2 files
- sphere_lebedev_rule and SciPy: 1 files
- MetalWalls: 2 files
- postg: 2 files
- Other programs: 3 files

## LAMMPS

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/core/angle_cosine.h` | ported from | `src/MOLECULE/angle_cosine.cpp` | e8c4c278a8 | GPL (version not stated) | 1 |
| `include/atomiverse/core/csvr.h` | follow | `src/EXTRA-FIX/fix_temp_csvr.cpp`, `src/compute_temp_com.cpp` | e8c4c278a8 | GPL-2.0-only | 2 |
| `include/atomiverse/core/dynamics_math.h` | cites | `src/fix_nh.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | not stated | 3 |
| `include/atomiverse/core/ghost_contract.h` | cites | `src/atom_vec.cpp` | 78a7ddf | GPL-2.0-only | 4 |
| `include/atomiverse/core/internal/angle_charmm.h` | port of | `src/MOLECULE/angle_charmm.cpp`, `src/angle.cpp` | e8c4c278a8 | GPL (version not stated) | 5 |
| `include/atomiverse/core/internal/angle_cosine_squared.h` | port of | `src/MOLECULE/angle_cosine_squared.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 6 |
| `include/atomiverse/core/internal/cvff_force.h` | adapted from | `src/MOLECULE/improper_cvff.cpp` | stable_22Jul2025, c7ae612a9497 | GPL (version not stated) | 7 |
| `include/atomiverse/core/lj_pme.h` | cites | `src/KSPACE/pair_lj_long_coul_long.cpp`, `pppm_disp.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL-2.0-only | 8 |
| `include/atomiverse/core/lj_type_table.h` | ported from | `src/pair_lj_cut.cpp`, `src/KSPACE/pair_lj_cut_coul_long.cpp`, `src/pair.cpp` | e8c4c278a8 | GPL (version not stated) | 9 |
| `include/atomiverse/core/neighbor_check.h` | ported from | `src/neighbor.cpp`, `src/domain.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | not stated | 10 |
| `include/atomiverse/core/pppm_accuracy.h` | ported from | `src/KSPACE/pppm.cpp`, `src/kspace.cpp` | e8c4c278a8 | GPL (version not stated) | 11 |
| `include/atomiverse/core/pppm_ik.h` | ported from | `src/KSPACE/pppm.cpp` | e8c4c278a8 | GPL-2.0-only | 12 |
| `include/atomiverse/core/precision.h` | ports | not stated | not stated | not stated | 13 |
| `include/atomiverse/core/respa.h` | ported from | `src/respa.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL-2.0-only | 14 |
| `include/atomiverse/core/sllod_flow.h` | ported from, follows | `src/fix_deform.cpp`, `src/domain.cpp`, `src/fix_nvt_sllod.cpp`, `src/fix_nh.cpp`, `fix_deform.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79, stable_22Jul2025, c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 15, 16 |
| `include/atomiverse/core/steele.h` | cites | `src/fix_wall_lj1043.cpp` | stable_22Jul2025 | not stated | 17 |
| `include/atomiverse/core/velocity_create.h` | mirrors | `velocity.cpp` | not stated | not stated | 18 |
| `include/atomiverse/core/wall_lj.h` | cites | `src/fix_wall_lj{93,126}.cpp` | stable_22Jul2025 | not stated | 19 |
| `include/atomiverse/cpu/communication/comm.h` | transplanted | not stated | 78a7ddf | GPL-2.0-only | 20, 21 |
| `include/atomiverse/cpu/communication/comm_brick.h` | transplanted | `src/comm_brick.cpp` | 78a7ddf | GPL-2.0-only | 21, 22 |
| `include/atomiverse/cpu/communication/halo.h` | transplanted | `src/comm_brick.cpp` | 970d4ba, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 23 |
| `include/atomiverse/cpu/communication/rebalance.h` | transplanted | `src/balance.cpp` | 78a7ddf | GPL-2.0-only | 24 |
| `include/atomiverse/cpu/component/comm.h` | transplanted | not stated | 78a7ddf, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 25 |
| `include/atomiverse/cpu/component/component.h` | cites | `src/output.cpp`, `src/min.cpp` | not stated | not stated | 26, 27 |
| `include/atomiverse/cpu/component/neighbor_protocol.h` | follow | not stated | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL (version not stated) | 28 |
| `include/atomiverse/cpu/driver/runtime.h` | cites | `src/respa.cpp` | not stated | not stated | 29 |
| `include/atomiverse/cpu/dynamics/atom_sort.h` | after | `src/verlet.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 30 |
| `include/atomiverse/cpu/dynamics/barostat.h` | reference | `src/fix_press_berendsen.cpp`, `fix_press_berendsen.cpp` | not stated | not stated | 31, 32 |
| `include/atomiverse/cpu/dynamics/charge_packer.h` | cites | `fix_electrode_conp.cpp` | 78a7ddf | GPL-2.0-only | 33 |
| `include/atomiverse/cpu/dynamics/deform.h` | audited against | `lammps/src/fix_deform.cpp` | not stated | not stated | 34, 35 |
| `include/atomiverse/cpu/dynamics/fix_addforce.h` | mirrors | `lammps/src/fix_addforce.cpp` | not stated | not stated | 36 |
| `include/atomiverse/cpu/dynamics/fix_csvr.h` | port | `src/EXTRA-FIX/fix_temp_csvr.cpp`, `src/compute_temp_com.cpp` | e8c4c278a8 | GPL-2.0-only | 37 |
| `include/atomiverse/cpu/dynamics/fix_efield.h` | mirrors | `lammps/src/fix_efield.cpp` | not stated | not stated | 38 |
| `include/atomiverse/cpu/dynamics/fix_freeze.h` | mirrors | `lammps/src/fix_setforce.cpp` | not stated | not stated | 39 |
| `include/atomiverse/cpu/dynamics/fix_langevin.h` | mirrors, reference | `lammps/src/fix_langevin.cpp`, `src/fix_langevin.cpp` | not stated | not stated | 40, 41 |
| `include/atomiverse/cpu/dynamics/fix_oscillating_efield.h` | mirrors | `lammps/src/fix_efield.cpp` | not stated | not stated | 42 |
| `include/atomiverse/cpu/dynamics/fix_wall_lj1043.h` | mirrors | `lammps/src/fix_wall_lj1043.cpp` | not stated | not stated | 43 |
| `include/atomiverse/cpu/dynamics/init.h` | mirrors | `lammps/src/velocity.cpp`, `velocity.cpp` | not stated | not stated | 44 |
| `include/atomiverse/cpu/dynamics/md.h` | after | `src/verlet.cpp`, `code{.cpp` | not stated | not stated | 45 |
| `include/atomiverse/cpu/dynamics/nose_hoover.h` | mirrors, reference, mirror | `lammps/src/fix_nh.cpp`, `src/fix_nh.cpp`, `fix_nh.cpp` | not stated | not stated | 46, 47, 48 |
| `include/atomiverse/cpu/dynamics/nose_hoover_nh.h` | port of, reference, mirror | `fix_nh.cpp`, `src/fix_nh.cpp` | 22 Jul 2025 | not stated | 49, 50, 51, 52 |
| `include/atomiverse/cpu/dynamics/nve_limit.h` | mirrors | `lammps/src/fix_nve_limit.cpp`, `fix_nve_limit.cpp` | not stated | not stated | 53, 54 |
| `include/atomiverse/cpu/dynamics/nvt_sllod.h` | cites | `fix_nvt_sllod.cpp` | not stated | not stated | 55 |
| `include/atomiverse/cpu/dynamics/velocity_verlet.h` | mirrors | `lammps/src/fix_nve.cpp`, `fix_nve.cpp` | not stated | not stated | 56 |
| `include/atomiverse/cpu/frame/box.h` | derived from | not stated | not stated | not stated | 57 |
| `include/atomiverse/cpu/io/forcefield_coeffs.h` (was `include/atomiverse/cpu/io/lammps_coeffs.h`) | cites | not stated | not stated | not stated | 58 |
| `include/atomiverse/cpu/longrange/grid_remap.h` | ported from, ported | `src/KSPACE/remap.cpp` | e8c4c278a8 | GPL-2.0-only | 59, 60 |
| `include/atomiverse/cpu/longrange/pencil_fft.h` | ported from | `src/KSPACE/fft3d.cpp` | e8c4c278a8 | GPL-2.0-only | 61 |
| `include/atomiverse/cpu/longrange/pppm.h` | after, port | not stated | not stated | not stated | 62, 63, 64, 65 |
| `include/atomiverse/cpu/minimize/minimize.h` | cites | `src/min.cpp` | e8c4c278a8 | GPL-2.0-only | 66 |
| `include/atomiverse/cpu/neighbor/cell_list.h` | follow | `src/OPENMP/npair_bin_omp.cpp`, `src/npair_halffull.cpp`, `src/nbin_standard.cpp`, `src/nstencil_bin.cpp`, `src/npair_bin.cpp` | e8c4c278a8 | GPL (version not stated) | 67 |
| `include/atomiverse/cpu/neighbor/neighbor_list.h` | mirrors, after | `lammps/src/neighbor.cpp`, `neighbor.cpp`, `src/neighbor.cpp`, `src/npair_halffull.cpp` | e8c4c278a8, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL (version not stated) | 68, 69, 70 |
| `include/atomiverse/cpu/neighbor/pair_list.h` | follows | `src/npair_bin.cpp`, `src/comm_brick.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 71 |
| `include/atomiverse/cpu/potentials/angle_charmm.h` | port of | `src/MOLECULE/angle_charmm.cpp`, `src/angle.cpp` | e8c4c278a8 | GPL (version not stated) | 72 |
| `include/atomiverse/cpu/potentials/angle_cosine.h` | port of | `src/MOLECULE/angle_cosine.cpp` | e8c4c278a8 | GPL (version not stated) | 73 |
| `include/atomiverse/cpu/potentials/angle_cosine_squared.h` | port of | `src/MOLECULE/angle_cosine_squared.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 74 |
| `include/atomiverse/cpu/potentials/angle_fourier.h` | port of | `src/EXTRA-MOLECULE/angle_fourier.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 75 |
| `include/atomiverse/cpu/potentials/eam.h` | ported from | `src/OPENMP/pair_eam_omp.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 76 |
| `include/atomiverse/cpu/potentials/internal/tip4p_sites.h` | cites | `src/MOLECULE/pair_lj_cut_tip4p_cut.cpp` | not stated | not stated | 77 |
| `include/atomiverse/cpu/potentials/sw.h` | ported from | `src/OPENMP/pair_sw_omp.cpp`, `src/MANYBODY/pair_sw.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 78 |
| `include/atomiverse/cpu/record/mrec_recorder.h` | after | `src/verlet.cpp` | not stated | not stated | 79 |
| `include/atomiverse/cpu/record/xyz_recorder.h` | after | `src/verlet.cpp` | not stated | not stated | 80 |
| `include/atomiverse/cuda/asynchronous/async_consumer.cuh` | after | `src/output.cpp`, `src/min.cpp` | e8c4c278a8 | not stated | 81 |
| `include/atomiverse/cuda/component/component.cuh` | cites | `src/output.cpp`, `src/min.cpp` | not stated | not stated | 26, 27 |
| `include/atomiverse/cuda/driver/backend.cuh` | cites | `src/respa.cpp` | not stated | not stated | 82 |
| `include/atomiverse/cuda/dynamics/distance_constraints.cuh` | as in | `src/RIGID/fix_shake.cpp` | e8c4c278a8 | not stated | 83 |
| `include/atomiverse/cuda/dynamics/fix_csvr.cuh` | port | `src/EXTRA-FIX/fix_temp_csvr.cpp`, `src/compute_temp_com.cpp` | e8c4c278a8 | GPL-2.0-only | 37 |
| `include/atomiverse/cuda/dynamics/fix_efield.cuh` | port of | `src/fix_efield.cpp` | e8c4c278a8 | GPL (version not stated) | 84 |
| `include/atomiverse/cuda/dynamics/init.cuh` | mirrors | `velocity.cpp` | not stated | not stated | 85 |
| `include/atomiverse/cuda/dynamics/nose_hoover_nh.cuh` | port of, reference | `fix_nh.cpp` | not stated | not stated | 86, 87 |
| `include/atomiverse/cuda/longrange/pme.cuh` | derived from | not stated | not stated | not stated | 88 |
| `include/atomiverse/cuda/potentials/angle_charmm.cuh` | port of | `src/MOLECULE/angle_charmm.cpp`, `src/angle.cpp` | e8c4c278a8 | GPL (version not stated) | 5 |
| `include/atomiverse/cuda/potentials/angle_cosine.cuh` | port of | `src/MOLECULE/angle_cosine.cpp` | e8c4c278a8 | GPL (version not stated) | 89 |
| `include/atomiverse/cuda/potentials/angle_cosine_squared.cuh` | port of | `src/MOLECULE/angle_cosine_squared.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 90 |
| `include/atomiverse/portable/potentials/pair_lj_cut.h` (was `include/atomiverse/kokkos/potentials/pair_lj_cut.h`) | transplanted | `src/KOKKOS/pair_lj_cut_kokkos.cpp`, `src/pair_lj_cut.cpp` | e8c4c278 | GPL-2.0-only | 91 |
| `include/atomiverse/potentials/class2/terms.h` | ports of | `improper}_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 92 |
| `python/src/atomiverse/montecarlo.py` | cites | not stated | not stated | not stated | 93 |
| `src/core/lj_type_table.cpp` | ported from | `src/pair_lj_cut.cpp`, `src/KSPACE/pair_lj_cut_coul_long.cpp`, `src/pair.cpp` | e8c4c278a8 | GPL (version not stated) | 94 |
| `src/core/pppm_accuracy.cpp` | port of | `src/KSPACE/pppm.cpp`, `src/kspace.cpp` | e8c4c278a8 | GPL-2.0-only | 95 |
| `src/cpu/asynchronous/async_consumer.cpp` | cites | `src/output.cpp`, `src/min.cpp` | e8c4c278a8 | GPL-2.0-only | 96, 97 |
| `src/cpu/communication/atom_pack.cpp` | follow | `src/atom_vec.cpp` | e8c4c278a8 | GPL-2.0-only | 98 |
| `src/cpu/communication/comm_brick.cpp` | transplanted, follow, mirror | `src/comm_brick.cpp` | 970d4ba, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 99, 100, 101, 102, 103, 104 |
| `src/cpu/communication/domain.cpp` | transplanted | `src/domain.cpp`, `src/comm.cpp`, `src/procmap.cpp`, `src/atom_map.cpp` | 78a7ddf, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b, e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL-2.0-only | 105 |
| `src/cpu/communication/halo.cpp` | transplanted | `src/comm_brick.cpp` | 970d4ba, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b, e8c4c278a8 | GPL-2.0-only | 106, 107 |
| `src/cpu/communication/rebalance.cpp` | transplanted | `src/balance.cpp` | 78a7ddf, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 108 |
| `src/cpu/driver/runtime.cpp` | follows, structural copy, after, structural port | `src/verlet.cpp`, `src/neighbor.cpp`, `src/min.cpp`, `src/output.cpp`, `src/respa.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b, e8c4c278a8, e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL (version not stated), GPL-2.0-only | 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119 |
| `src/cpu/dynamics/atom_sort.cpp` | follow | `src/atom.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 120 |
| `src/cpu/dynamics/berendsen.cpp` | cites | `fix_temp_berendsen.cpp` | not stated | not stated | 121 |
| `src/cpu/dynamics/deform.cpp` | mirror | `lammps/src/fix_deform.cpp` | not stated | not stated | 122 |
| `src/cpu/dynamics/fix_aveforce.cpp` | cites | `src/fix_aveforce.cpp` | stable_22Jul2025 | not stated | 123 |
| `src/cpu/dynamics/fix_csvr.cpp` | port | not stated | e8c4c278a8 | not stated | 124 |
| `src/cpu/dynamics/fix_efield.cpp` | cites | `src/fix_efield.cpp` | e8c4c278a8 | GPL (version not stated) | 125 |
| `src/cpu/dynamics/fix_force_projection.cpp` | cites | `fix_lineforce.cpp`, `fix_planeforce.cpp` | stable_22Jul2025 | not stated | 126 |
| `src/cpu/dynamics/fix_smd_cvel.cpp` | cites | `EXTRA-FIX/fix_smd.cpp` | 22 Jul 2025 | not stated | 127 |
| `src/cpu/dynamics/fix_viscous.cpp` | cites | `src/fix_viscous.cpp` | stable_22Jul2025 | not stated | 128 |
| `src/cpu/dynamics/init.cpp` | mirrors | `velocity.cpp` | not stated | not stated | 129, 130 |
| `src/cpu/dynamics/nose_hoover.cpp` | cites | `src/fix_nh.cpp` | not stated | not stated | 131 |
| `src/cpu/dynamics/nose_hoover_nh.cpp` | follows, mirrors, mirror | `src/fix_nh.cpp`, `fix_nh.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL-2.0-only | 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147 |
| `src/cpu/dynamics/nve_limit.cpp` | mirrors | `lammps/src/fix_nve_limit.cpp`, `fix_nve_limit.cpp` | not stated | not stated | 148 |
| `src/cpu/dynamics/nvt_sllod.cpp` | ported from | `src/fix_nh.cpp`, `src/fix_nvt_sllod.cpp`, `src/fix_deform.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79, stable_22Jul2025, c7ae612a9497437412cb787b78769570f48653dd | GPL-2.0-only | 149 |
| `src/cpu/dynamics/parrinello_rahman_npt.cpp` | follows | `src/fix_nh.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 150 |
| `src/cpu/frame/box.cpp` | cites | `src/domain.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 151 |
| `src/cpu/longrange/grid_remap.cpp` | ported from | `src/KSPACE/remap.cpp` | e8c4c278a8 | GPL-2.0-only | 152 |
| `src/cpu/longrange/lj_pme.cpp` | after | `src/KSPACE/pppm_disp.cpp`, `pair_lj_long_coul_long.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL-2.0-only | 153 |
| `src/cpu/longrange/pencil_fft.cpp` | ported from | `src/KSPACE/fft3d.cpp` | e8c4c278a8 | GPL-2.0-only | 154 |
| `src/cpu/longrange/pppm.cpp` | structural port, port | `src/grid3d.cpp`, `remap.cpp`, `fft3d.cpp`, `src/KSPACE/pppm.cpp` | 78a7ddf, e8c4c278a8 | GPL-2.0-only | 155, 156 |
| `src/cpu/minimize/opt_log.cpp` | cites | `src/min.cpp`, `src/output.cpp` | e8c4c278a8 | GPL-2.0-only | 157 |
| `src/cpu/minimize/trajectory_writer.cpp` | cites | `src/min.cpp`, `src/min_cg.cpp`, `src/output.cpp` | e8c4c278a8 | GPL-2.0-only | 158 |
| `src/cpu/neighbor/cell_list.cpp` | adapted from | `src/nbin.cpp`, `src/nbin_standard.cpp`, `src/OPENMP/npair_bin_omp.cpp`, `src/nstencil_bin.cpp`, `src/npair_bin.cpp`, `src/npair_halffull.cpp` | e8c4c278a8 | GPL-2.0-only | 159 |
| `src/cpu/potentials/angle_charmm.cpp` | port of | `src/MOLECULE/angle_charmm.cpp`, `src/angle.cpp` | e8c4c278a8 | GPL (version not stated) | 72 |
| `src/cpu/potentials/angle_cosine.cpp` | port of | `src/MOLECULE/angle_cosine.cpp` | e8c4c278a8 | GPL (version not stated) | 160 |
| `src/cpu/potentials/angle_cosine_squared.cpp` | port of | `src/MOLECULE/angle_cosine_squared.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 161 |
| `src/cpu/potentials/angle_fourier.cpp` | port of | `src/EXTRA-MOLECULE/angle_fourier.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 75 |
| `src/cpu/potentials/class2/angle_class2.cpp` | port of | `src/CLASS2/angle_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 162 |
| `src/cpu/potentials/class2/bond_class2.cpp` | port of | `src/CLASS2/bond_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 163 |
| `src/cpu/potentials/class2/dihedral_class2.cpp` | port of | `src/CLASS2/dihedral_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 164 |
| `src/cpu/potentials/class2/improper_class2.cpp` | port of | `src/CLASS2/improper_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 165 |
| `src/cpu/potentials/class2/pair_lj_class2_coul_long.cpp` | port of | `src/CLASS2/pair_lj_class2_coul_long.cpp` | e8c4c278a8 | GPL (version not stated) | 166 |
| `src/cpu/potentials/dihedral_fourier.cpp` | cites | `src/EXTRA-MOLECULE/dihedral_fourier.cpp` | not stated | not stated | 167 |
| `src/cpu/potentials/dihedral_table.cpp` | cites | `src/MOLECULE/dihedral_table.cpp` | stable_22Jul2025 | not stated | 168 |
| `src/cpu/potentials/eam.cpp` | ported from | `src/MANYBODY/pair_eam.cpp`, `src/OPENMP/pair_eam_omp.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 169 |
| `src/cpu/potentials/improper_cvff.cpp` | cites | `src/MOLECULE/improper_cvff.cpp` | not stated | not stated | 170 |
| `src/cpu/potentials/internal/screened_lj_compute.h` | ported from | `src/KSPACE/pair_lj_cut_coul_long.cpp`, `src/CLASS2/pair_lj_class2_coul_long.cpp` | e8c4c278a8 | GPL (version not stated) | 171 |
| `src/cpu/potentials/pair_lj_cut.cpp` | follows | `src/pair_lj_cut.cpp`, `src/compute_pe.cpp`, `src/compute_pressure.cpp` | e8c4c278a8 | GPL (version not stated) | 172 |
| `src/cpu/potentials/sw.cpp` | ported from, as in | `src/OPENMP/pair_sw_omp.cpp`, `src/MANYBODY/pair_sw.cpp`, `pair_sw_omp.cpp` | a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b | GPL-2.0-only | 78, 173 |
| `src/cpu/potentials/tersoff.cpp` | ported from | `src/OPENMP/pair_tersoff_omp.cpp`, `src/MANYBODY/pair_tersoff.cpp` | e8c4c278a8, stable_22Jul2025 | GPL-2.0-only | 174 |
| `src/cpu/record/density_cube_writer.cpp` | cites | `src/min.cpp`, `src/output.cpp` | e8c4c278a8 | GPL-2.0-only | 175 |
| `src/cpu/record/mrec_recorder.cpp` | after | `src/output.cpp`, `src/verlet.cpp` | e8c4c278a8 | GPL-2.0-only | 176 |
| `src/cpu/record/orbital_cube_writer.cpp` | cites | `src/min.cpp`, `src/output.cpp` | e8c4c278a8 | GPL-2.0-only | 175 |
| `src/cpu/record/thermo.cpp` | after | `src/output.cpp`, `src/verlet.cpp`, `src/min.cpp` | e8c4c278a8 | GPL-2.0-only | 177 |
| `src/cpu/record/xyz_recorder.cpp` | after | `src/output.cpp`, `src/verlet.cpp` | e8c4c278a8 | GPL-2.0-only | 176 |
| `src/cuda/asynchronous/capture_buffer.cu` | after | `src/output.cpp`, `src/min.cpp` | e8c4c278a8 | GPL-2.0-only | 178, 179 |
| `src/cuda/driver/driver.cu` | after, structural port | `src/min.cpp`, `src/output.cpp`, `src/respa.cpp` | e8c4c278a8, e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL-2.0-only | 118, 180, 181, 182 |
| `src/cuda/dynamics/deform.cu` | cites | `src/fix_deform.cpp` | not stated | not stated | 183 |
| `src/cuda/dynamics/fix_addforce.cu` | cites | `src/fix_addforce.cpp` | stable_22Jul2025 | not stated | 184 |
| `src/cuda/dynamics/fix_csvr.cu` | port | not stated | e8c4c278a8 | not stated | 185 |
| `src/cuda/dynamics/fix_efield.cu` | port of | `src/fix_efield.cpp` | e8c4c278a8 | GPL (version not stated) | 186 |
| `src/cuda/dynamics/nose_hoover_nh.cu` | ported from | `src/KOKKOS/fix_nh_kokkos.cpp`, `src/fix_nh.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL-2.0-only | 187 |
| `src/cuda/dynamics/nvt_sllod.cu` | ported from | `src/fix_nh.cpp`, `src/fix_nvt_sllod.cpp`, `src/fix_deform.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79, stable_22Jul2025, c7ae612a9497437412cb787b78769570f48653dd | GPL-2.0-only | 149 |
| `src/cuda/longrange/lj_pme.cu` | after | `src/KSPACE/pppm_disp.cpp`, `pair_lj_long_coul_long.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL-2.0-only | 188 |
| `src/cuda/longrange/pme.cu` | cites | `src/KSPACE/pppm.cpp` | e8c4c278a8 | GPL-2.0-only | 189 |
| `src/cuda/longrange/pme_stencil.cuh` | after | `src/KSPACE/pppm.cpp` | e8c4c278a8 | GPL-2.0-only | 190 |
| `src/cuda/minimize/minimize.cu` | cites | `src/min.cpp` | e8c4c278a8 | GPL-2.0-only | 191 |
| `src/cuda/neighbor/fused_search.cu` | follows | `src/neighbor.cpp` | e8c4c278a8599165a0321ebfcb4e4046ef79ad79 | GPL-2.0-only | 192 |
| `src/cuda/potentials/angle_charmm.cu` | port of | `src/MOLECULE/angle_charmm.cpp`, `src/angle.cpp` | e8c4c278a8 | GPL (version not stated) | 5 |
| `src/cuda/potentials/angle_cosine.cu` | port of | `src/MOLECULE/angle_cosine.cpp` | e8c4c278a8 | GPL (version not stated) | 193 |
| `src/cuda/potentials/angle_cosine_squared.cu` | port of | `src/MOLECULE/angle_cosine_squared.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 90 |
| `src/cuda/potentials/angle_fourier.cu` | port of | `src/EXTRA-MOLECULE/angle_fourier.cpp`, `src/angle.cpp` | c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 75 |
| `src/cuda/potentials/class2/angle_class2.cu` | port of | `src/CLASS2/angle_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 194 |
| `src/cuda/potentials/class2/bond_class2.cu` | port of | `src/CLASS2/bond_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 195 |
| `src/cuda/potentials/class2/dihedral_class2.cu` | port of | `src/CLASS2/dihedral_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 196 |
| `src/cuda/potentials/class2/improper_class2.cu` | port of | `src/CLASS2/improper_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 197 |
| `src/cuda/potentials/class2/pair_lj_class2_coul_long.cu` | port of | `src/CLASS2/pair_lj_class2_coul_long.cpp` | e8c4c278a8 | GPL (version not stated) | 198 |
| `src/cuda/potentials/internal/harmonic_angle.cuh` | port of | `src/MOLECULE/angle_charmm.cpp`, `src/angle.cpp`, `src/MOLECULE/angle_harmonic.cpp`, `src/MOLECULE/angle_cosine_squared.cpp` | e8c4c278a8, c7ae612a9497437412cb787b78769570f48653dd | GPL (version not stated) | 199 |
| `src/cuda/potentials/internal/screened_pair.cuh` | cites | `src/KSPACE/pair_lj_cut_coul_long.cpp`, `src/CLASS2/pair_lj_class2_coul_long.cpp` | e8c4c278a8 | not stated | 200 |
| `src/cuda/potentials/pair_lj_cut.cu` | follow | `src/pair_lj_cut.cpp`, `src/compute_pe.cpp`, `src/compute_pressure.cpp` | e8c4c278a8 | GPL (version not stated) | 201 |
| `src/cuda/potentials/pair_lj_cut_coul_long.cu` | reference | `src/compute_pe.cpp`, `src/compute_pressure.cpp` | e8c4c278a8 | GPL (version not stated) | 202 |
| `src/portable/potentials/pair_lj_cut.cpp` (was `src/kokkos/potentials/pair_lj_cut.cpp`) | port of | not stated | not stated | not stated | 203 |
| `src/potentials/class2/lj_class2_table.cpp` | port of | `src/CLASS2/pair_lj_class2.cpp` | e8c4c278a8 | GPL (version not stated) | 204 |

**[1]** `include/atomiverse/core/angle_cosine.h`

~~~~text
Ported from LAMMPS `src/MOLECULE/angle_cosine.cpp`
(`AngleCosine::compute`), checkout SHA e8c4c278a8:

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  Copyright (2003) Sandia Corporation. Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software. This software is distributed under
  the GNU General Public License.
~~~~

**[2]** `include/atomiverse/core/csvr.h`

~~~~text
Bussi, Donadio, Parrinello, "Canonical sampling through velocity
rescaling", J. Chem. Phys. **126**, 014101 (2007), Eq. (A7); the noise
sum and the group/bias semantics follow LAMMPS
`src/EXTRA-FIX/fix_temp_csvr.cpp` (`end_of_step`, `resamplekin`,
`sumnoises`) and `src/compute_temp_com.cpp` (`dof_compute`,
`remove_bias_all`). Port reference: e8c4c278a8.
Copyright (2003) Sandia Corporation. Under Contract DE-AC04-94AL85000,
the U.S. Government retains certain rights. GPL-2.0-only.
~~~~

**[3]** `include/atomiverse/core/dynamics_math.h`

~~~~text
LAMMPS src/fix_nh.cpp, nhc_temp_integrate and nhc_press_integrate,
e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia Corporation.
Under Contract DE-AC04-94AL85000 the U.S. Government retains certain rights.
@param acceleration Outer-link accelerations carried across changes of target
temperature. At constant target their values can be reconstructed.
Martyna et al., JCP 97, 2635 (1992), doi:10.1063/1.463940.
The drag is applied at every backward link, never on the forward sweep.
~~~~

**[4]** `include/atomiverse/core/ghost_contract.h`

~~~~text
The same idea as LAMMPS' `AtomVec::default_comm` / `default_border` /
`default_reverse` (`src/atom_vec.cpp:36-40`, checkout `78a7ddf`): a few
fields are the engine's own product rather than any component's request.
Stated in the SAME vocabulary, as the SAME kind of constexpr table — there
is no privileged second way to put something on a wire.

Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[5]** `include/atomiverse/core/internal/angle_charmm.h`, `include/atomiverse/cuda/potentials/angle_charmm.cuh`, `src/cuda/potentials/angle_charmm.cu`

~~~~text
Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
(e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
~~~~

**[6]** `include/atomiverse/core/internal/angle_cosine_squared.h`

~~~~text
Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
Copyright (2003) Sandia Corporation. GNU General Public License.
~~~~

**[7]** `include/atomiverse/core/internal/cvff_force.h`

~~~~text
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
-------------------------------------------------------------------------
Adapted from LAMMPS src/MOLECULE/improper_cvff.cpp,
ImproperCvff::compute, stable_22Jul2025 (c7ae612a9497).
~~~~

**[8]** `include/atomiverse/core/lj_pme.h`

~~~~text
@file core/lj_pme.h
@brief Dispersion split from LAMMPS src/KSPACE/pair_lj_long_coul_long.cpp
(compute) and pppm_disp.cpp (init_coeffs, setup, compute_gf_6, compute),
c7ae612a9497437412cb787b78769570f48653dd.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[9]** `include/atomiverse/core/lj_type_table.h`

~~~~text
Ported from LAMMPS `PairLJCut::init_one` (`src/pair_lj_cut.cpp`),
`PairLJCutCoulLong::init_one` (`src/KSPACE/pair_lj_cut_coul_long.cpp`)
and `Pair::mix_energy` / `Pair::mix_distance` (`src/pair.cpp`, mix
arithmetic), LAMMPS checkout `e8c4c278a8`:

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  LAMMPS development team: developers@lammps.org

  Copyright (2003) Sandia Corporation.  Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software.  This software is distributed under
  the GNU General Public License.
~~~~

**[10]** `include/atomiverse/core/neighbor_check.h`

~~~~text
Ported from LAMMPS (https://www.lammps.org/, Sandia National
Laboratories), `src/neighbor.cpp` `Neighbor::check_distance` and
`src/domain.cpp` `Domain::box_corners` / `lamda_box_corners`, SHA
e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
Corporation. Under the terms of Contract DE-AC04-94AL85000 with Sandia
Corporation, the U.S. Government retains certain rights in this
software. Distributed under the GNU General Public License, version 2.
~~~~

**[11]** `include/atomiverse/core/pppm_accuracy.h`

~~~~text
Ported from LAMMPS `src/KSPACE/pppm.cpp` (`PPPM::PPPM` `acons` table,
`PPPM::init`, `set_grid_global`, `compute_df_kspace`,
`estimate_ik_error`, `adjust_gewald`, `newton_raphson_f`, `derivf`,
`final_accuracy`) and `src/kspace.cpp` (`two_charge`, `lamda2xT`,
`x2lamdaT`), checkout e8c4c278a8:

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  LAMMPS development team: developers@lammps.org

  Copyright (2003) Sandia Corporation.  Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software.  This software is distributed under
  the GNU General Public License.
~~~~

**[12]** `include/atomiverse/core/pppm_ik.h`

~~~~text
Ported from LAMMPS `src/KSPACE/pppm.cpp` and `src/KSPACE/pppm.h`,
checkout e8c4c278a8: `set_grid_local` (`shift`, `shiftone`, `nlower`,
`nupper`), `particle_map` / `make_rho` (grid point and offset of a
charge), `compute_gf_denom` / `gf_denom`, `compute_gf_ik` /
`compute_gf_ik_triclinic` and `factorable`.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[13]** `include/atomiverse/core/precision.h`

~~~~text
### Integer tiers (ports LAMMPS `src/lmptype.h` roles)
Each role is sized independently so 64-bit width is paid only where a count
can actually overflow 32 bits.
~~~~

**[14]** `include/atomiverse/core/respa.h`

~~~~text
Level defaults and ordering rules ported from LAMMPS src/respa.cpp
(Respa::Respa, Respa::init, Respa::reset_dt),
e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
Corporation. GPL-2.0-only. LAMMPS's inner/middle/outer pair split and
hybrid sub-style levels have no counterpart here.
~~~~

**[15]** `include/atomiverse/core/sllod_flow.h`

~~~~text
Ported from LAMMPS (https://www.lammps.org/, Sandia National
Laboratories), SHA e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright
(2003) Sandia Corporation. Under the terms of Contract DE-AC04-94AL85000
with Sandia Corporation, the U.S. Government retains certain rights in
this software. Distributed under the GNU General Public License,
version 2.
  * `MathExtra::multiply_shape_shape` (`src/math_extra.h`)
  * `Domain::set_global_box` h_inv, `Domain::x2lamda` / `lamda2x`
  * `FixDeform::init` ERATE `h_rate` / `h_ratelo` (`src/fix_deform.cpp`)
  * `FixDeform::update_domain` tilt continuity and the `flip yes` box
    flip decision, `FixDeform::pre_exchange` (`src/fix_deform.cpp`)
  * Shear uses stable_22Jul2025 (c7ae612a9497437412cb787b78769570f48653dd)
    FixNVTSllod::nh_v_temp and FixNH::nve_x.
  * `Domain::image_flip`, `Domain::remap_all` (positions only)
    (`src/domain.cpp`)
  * `FixNVTSllod::nve_x` (`src/fix_nvt_sllod.cpp`), psllod = 0
  * `ComputeTempDeform::{remove,apply}_deform_bias`
  * `Domain::pbc` deform_vremap image signs
  * `FixNH::nhc_temp_integrate` (`src/fix_nh.cpp`): `sllod_nhc_half` is
    its nc_tchain = 1, drag = 0 half-step for any `tchain`
~~~~

**[16]** `include/atomiverse/core/sllod_flow.h`

~~~~text
Undeformed components keep their current value (LAMMPS style NONE).
The deformed tilt follows the linear ERATE path shifted by whole box
lengths to the value closest to the current tilt (`update_domain`), so
the path continues after a flip. LAMMPS also shifts xz by xy whenever it
shifts a yz target; for a NONE xz that double-counts the xz change the
flip already made, so only the deformed tilt is shifted here.
The flip test then mirrors `FixDeform::update_box` (fix_deform.cpp:1181):
any |tilt| beyond half its box length flips, yz first (moving xz by
xy), the cell stays unflipped until `sllod_apply_flip`.
@return Symmetric edge origin shift (`sllod_edge_shift`) [Angstrom].
~~~~

**[17]** `include/atomiverse/core/steele.h`

~~~~text
LAMMPS stable_22Jul2025, src/fix_wall_lj1043.cpp, precompute and wall_particle.
~~~~

**[18]** `include/atomiverse/core/velocity_create.h`

~~~~text
Mirrors LAMMPS `velocity create ... dist` (`velocity.cpp:38`,
`enum { UNIFORM, GAUSSIAN }`):
 - `uniform`  — each component drawn from `U(-0.5, 0.5)`
                (`random->uniform() - 0.5`, velocity.cpp:276), then
                scaled by `1/sqrt(m)`.
 - `gaussian` — each component drawn from `N(0, 1)`
                (`random->gaussian()`, velocity.cpp:280), then scaled
                by `1/sqrt(m)`.
~~~~

**[19]** `include/atomiverse/core/wall_lj.h`

~~~~text
LAMMPS stable_22Jul2025 src/fix_wall_lj{93,126}.cpp, precompute and
wall_particle. P selects the repulsive power, hence also the attractive one.
~~~~

**[20]** `include/atomiverse/cpu/communication/comm.h`

~~~~text
Algorithm and communication structure transplanted from LAMMPS
`src/comm.h` (checkout `78a7ddf`, 2026-08-25). Public API is ATV-native:
methods take `LaunchContext` (Frame + DD) rather than a LAMMPS `Pointers`
bag. `forward_comm(Packer&)` replays the Halo sendlists through a
`ForwardPacker` (`component/comm.h`).
~~~~

**[21]** `include/atomiverse/cpu/communication/comm.h`, `include/atomiverse/cpu/communication/comm_brick.h`

~~~~text
Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[22]** `include/atomiverse/cpu/communication/comm_brick.h`

~~~~text
Algorithm and communication structure transplanted from LAMMPS
`src/comm_brick.cpp` (checkout `78a7ddf`, 2026-08-25). Structural
reimplementation of `CommBrick::forward_comm` / `reverse_comm` /
`exchange` / `borders` over a private `comm::Halo` swap table — not a
verbatim dump. Public API is ATV-native (`cpu::Comm`).
~~~~

**[23]** `include/atomiverse/cpu/communication/halo.h`

~~~~text
Algorithm and communication structure transplanted from LAMMPS
`src/comm_brick.cpp` sendlist (checkout `970d4ba`, 2026-08-27).
Structural reimplementation of the swap-table derivation (`maxneed`,
`sendlist`, `firstrecv`, `sendself`) — not a verbatim dump. Public API
is ATV-native (`comm::Halo`). Triclinic slab and self-image extensions
follow src/comm_brick.cpp at a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[24]** `include/atomiverse/cpu/communication/rebalance.h`

~~~~text
Algorithm and communication structure transplanted from LAMMPS
`src/balance.cpp` (`balance dynamic xyz`, checkout `78a7ddf`).

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[25]** `include/atomiverse/cpu/component/comm.h`

~~~~text
Algorithm transplanted from LAMMPS `src/fix.h` `pack_forward_comm` /
`unpack_forward_comm` (checkout `78a7ddf`, 2026-08-25). Public API is
ATV-native: a packer fills a `double` buffer from its own arrays; `Comm`
replays the Halo sendlists and posts MPI. Plugins include this header,
never `atom_pack.h`.

Reverse protocol ported from LAMMPS `src/pair.h`, checkout
`a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[26]** `include/atomiverse/cpu/component/component.h`, `include/atomiverse/cuda/component/component.cuh`

~~~~text
@brief Output of the current state at the start of a run (LAMMPS
       `Output::setup`, src/output.cpp).
~~~~

**[27]** `include/atomiverse/cpu/component/component.h`, `include/atomiverse/cuda/component/component.cuh`

~~~~text
@brief Forced output of the final state when a minimization stops
       before its iteration budget (LAMMPS `Min::run`, src/min.cpp:
       on any stop condition but MAXITER, `output->write` runs at the
       final `update->ntimestep` with every dump and thermo due).
~~~~

**[28]** `include/atomiverse/cpu/component/neighbor_protocol.h`

~~~~text
Split out of `Component` (arch-refactor-03-neighbor), following the
`PairEvaluator` opt-in precedent: the consumer side
(pair styles, real-space electrostatics) and the supply side
(`cpu::md::NeighborList`) are disjoint populations, so they get two
independent protocols — mirroring the halo protocol's send/recv split.
A component that participates inherits the protocol alongside
`Component` and overrides the matching `as_*` accessor to return
`this`; the driver infrastructure scan probes those typed accessors —
no `dynamic_cast`, no `name()` matching.
Per-consumer half/full requests follow LAMMPS src/neigh_request.h,
a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b. Copyright (2003) Sandia
Corporation. Under Contract DE-AC04-94AL85000, the U.S. Government retains
certain rights. Distributed under the GNU General Public License.
~~~~

**[29]** `include/atomiverse/cpu/driver/runtime.h`

~~~~text
── rRESPA (LAMMPS src/respa.cpp) ─────────────────────────────────
Level of every op of every slot under `context_.md.respa`: -1 runs
on every level, k >= 0 only on level k. Compiled and validated by
`compile_respa_()` with the plan.
~~~~

**[30]** `include/atomiverse/cpu/dynamics/atom_sort.h`

~~~~text
LAMMPS `src/verlet.cpp` invokes `Atom::sort()` between exchange and borders
at the first reneighbor after Nfreq steps (`atom_modify sort Nfreq binsize`).
Runtime follows this ordering for serial and MPI. Reordering owned rows
rebuilds tag maps and invalidates local-index caches before ghost creation.
Port reference: a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Copyright (2003) Sandia Corporation. Under Contract DE-AC04-94AL85000,
the U.S. Government retains certain rights. GPL-2.0-only.
~~~~

**[31]** `include/atomiverse/cpu/dynamics/barostat.h`

~~~~text
── LAMMPS correspondence (`src/fix_press_berendsen.cpp`) ────────────

Reference: LAMMPS `src/fix_press_berendsen.cpp`, fetched verbatim
(`github.com/lammps/lammps`, branch `stable`). Per-parameter audit:
~~~~

**[32]** `include/atomiverse/cpu/dynamics/barostat.h`

~~~~text
`bulk_modulus` defaults to LAMMPS's `bulkmodulus = 10.0`
(`fix_press_berendsen.cpp:52`), in the run's pressure unit like the
target (real: atm, metal: bar). The earlier default of 1.0 dated from
pressures in eV/Å³, where it meant ~1.6 Mbar; read in bar or atm it made
the dilation ~10⁶ times more aggressive than intended.
~~~~

**[33]** `include/atomiverse/cpu/dynamics/charge_packer.h`

~~~~text
Shared by the six owned-charge solvers. Charge is a scalar; a periodic
image flag must not translate it. LAMMPS twin: `fix_electrode_conp.cpp`
`pack_forward_comm` (checkout `78a7ddf`).

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[34]** `include/atomiverse/cpu/dynamics/deform.h`

~~~~text
`Deform` reproduces the per-axis strain control of LAMMPS
`lammps/src/fix_deform.cpp` for the two uniaxial-tension modes
`erate` and `trate`. At each `initial_integrate` call it sets the
chosen box edge to a target length and affinely remaps every owned
atom's coordinate along that axis (= LAMMPS `remap x`, the default).
Multi-rank: every rank applies the same deterministic scaling, so the
box stays consistent across ranks without any explicit collective.
~~~~

**[35]** `include/atomiverse/cpu/dynamics/deform.h`

~~~~text
Audited against `lammps/src/fix_deform.cpp` (fetched verbatim from
the LAMMPS `stable` branch). Functions cited: `FixDeform::init()`
(the `lo_start`/`hi_start` snapshot and ERATE/TRATE `lo_stop`/
`hi_stop` setup) and `FixDeform::apply_strain()` (the per-step
`lo_target`/`hi_target` update).
~~~~

**[36]** `include/atomiverse/cpu/dynamics/fix_addforce.h`

~~~~text
Mirrors LAMMPS `fix addforce fx fy fz` for the **constant** force path
(`lammps/src/fix_addforce.cpp`, group = one atom type):
~~~~

**[37]** `include/atomiverse/cpu/dynamics/fix_csvr.h`, `include/atomiverse/cuda/dynamics/fix_csvr.cuh`

~~~~text
Port reference: LAMMPS `src/EXTRA-FIX/fix_temp_csvr.cpp` and
`src/compute_temp_com.cpp`, e8c4c278a8.
Copyright (2003) Sandia Corporation. Under Contract DE-AC04-94AL85000,
the U.S. Government retains certain rights. GPL-2.0-only.
~~~~

**[38]** `include/atomiverse/cpu/dynamics/fix_efield.h`

~~~~text
Mirrors LAMMPS `fix efield Ex Ey Ez` for the **constant** field path
(`lammps/src/fix_efield.cpp`, charge interactions only):
~~~~

**[39]** `include/atomiverse/cpu/dynamics/fix_freeze.h`

~~~~text
Mirrors LAMMPS `fix setforce fx fy fz` with all three components zero on a
wall / electrode group (`lammps/src/fix_setforce.cpp`): after forces are
accumulated, selected atoms have \(F \leftarrow 0\). Combined with initial
`velocity wall set 0 0 0`, velocity-Verlet then leaves those atoms fixed.
~~~~

**[40]** `include/atomiverse/cpu/dynamics/fix_langevin.h`

~~~~text
Mirrors LAMMPS `fix langevin Tstart Tstop damp seed`
(`lammps/src/fix_langevin.cpp`). At every step, before the velocity
update, two forces are added per atom:
~~~~

**[41]** `include/atomiverse/cpu/dynamics/fix_langevin.h`

~~~~text
Reference: LAMMPS `src/fix_langevin.cpp`
(github.com/lammps/lammps, branch `stable`, fetched 2026-05-20).
Audit verdict per parameter (spec lammps-api-align-03-thermostats):
~~~~

**[42]** `include/atomiverse/cpu/dynamics/fix_oscillating_efield.h`

~~~~text
Mirrors LAMMPS `fix efield` with equal-style variable components
(`lammps/src/fix_efield.cpp`, charge interactions):
~~~~

**[43]** `include/atomiverse/cpu/dynamics/fix_wall_lj1043.h`

~~~~text
Mirrors LAMMPS `fix wall/lj1043` (`lammps/src/fix_wall_lj1043.cpp`):
integrated LJ continuum wall (Steele, *Surf. Sci.* **36**, 317 (1973)).
~~~~

**[44]** `include/atomiverse/cpu/dynamics/init.h`

~~~~text
`InitVelocity` mirrors the LAMMPS `velocity create` command. Audited
against `lammps/src/velocity.cpp` (`stable` branch) —
`Velocity::create()` (velocity.cpp:160).

| LAMMPS keyword / behaviour    | `InitVelocity`              | Default            | Verdict |
|-------------------------------|-----------------------------|--------------------|---------|
| `velocity create T seed`      | `(temperature, seed)` ctor  | —                  | aligned (semantic parameter order) |
| `dist uniform` / `dist gaussian` | `VelocityDist` ctor arg  | `gaussian`         | **documented divergence**: LAMMPS defaults to `dist uniform` (velocity.cpp:86, `dist_flag = UNIFORM`). Atomiverse keeps `gaussian` as its default because a Gaussian draw *is* the physically-correct Maxwell-Boltzmann distribution; LAMMPS's `uniform` default is a historical convenience and is rescaled to the same temperature regardless. Both modes are exposed; only the default differs. |
| `mom yes` (zero linear momentum) | always removes COM velocity | always (`mom yes`) | aligned — `Velocity::zero_momentum()` (velocity.cpp:738) subtracts `Vcm`; `InitVelocity` does the same. A `mom no` opt-out is not exposed (no use case in the Atomiverse pipeline). |
| `rot no` (zero angular momentum) | not done                  | `rot no`           | aligned — LAMMPS default is `rot no` (velocity.cpp:89, `rotation_flag = 0`); `rot yes` is deferred. |
| `seed` (positive int)         | `unsigned seed` ctor arg    | —                  | aligned (semantic); the RNG itself differs — Atomiverse uses `std::mt19937`, LAMMPS uses `RanPark`. The seed→stream mapping is therefore not bit-identical (documented RNG divergence). |
| exact temperature             | post-COM-removal rescale    | always             | aligned — `Velocity::create()` calls `rescale(t, t_desired)` (velocity.cpp:368, `factor = sqrt(t_new/t_old)`) *after* `zero_momentum()`. `InitVelocity` replicates this: after the COM subtraction it measures the kinetic temperature (`3N − 3` DOF) and scales all velocities by `sqrt(T_target / T_measured)`, so the measured temperature equals the requested `T` exactly. |
~~~~

**[45]** `include/atomiverse/cpu/dynamics/md.h`

~~~~text
Phase skeleton is LAMMPS `Verlet::run` (`src/verlet.cpp`): after
`initial_integrate`, `nflag = neighbor->decide()`; `nflag==0` →
`comm->forward_comm()`; else `comm->exchange()` + `comm->borders()` +
`neighbor->build()`; after force, `comm->reverse_comm()` (newton).
Halo/Migrate/NeighborList are Verlet engine ops, not independent
Plan cadences.

Usage (LAMMPS-shaped):
@code{.cpp}
cpu::md::MD sim;
sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.8});
sim.set_neighbor(cpu::md::NeighborList<>{6.8, 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{0.001});
sim.set_thermo(100);
sim.build();
sim.run(frame, 1000);
@endcode
~~~~

**[46]** `include/atomiverse/cpu/dynamics/nose_hoover.h`

~~~~text
Mirrors LAMMPS `fix nvt temp Tstart Tstop Tdamp` (the NVT branch of
`FixNH`, `lammps/src/fix_nh.cpp`). Updates the thermostat variable
`xi_` from the kinetic-energy error and rescales velocities to drive
the system toward the live target temperature.
~~~~

**[47]** `include/atomiverse/cpu/dynamics/nose_hoover.h`

~~~~text
Reference: LAMMPS `src/fix_nh.cpp` NVT branch (`tstat_flag`)
(github.com/lammps/lammps, branch `stable`, fetched 2026-05-20).
Audit verdict per parameter (spec lammps-api-align-03-thermostats):

  | Aspect            | LAMMPS `fix nvt temp`                               | This class                          | Verdict |
  |-------------------|-----------------------------------------------------|-------------------------------------|---------|
  | Argument order    | `temp Tstart Tstop Tdamp` (`fix_nh.cpp:132-135`)    | ctor `(T_start, tau_T, dt)` + `set_T_stop` | aligned (rename) |
  | `Tdamp` meaning   | thermostat coupling *time constant* [time]; `t_freq = 1/t_period` (`fix_nh.cpp:511`) | `tau_T` [fs]; `Q_ = Nf·kB·T·tau_T²`  | aligned (renamed `tau`→`tau_T`) |
  | Temperature spec  | `Tstart`/`Tstop` linear ramp (`compute_temp_target()`, `fix_nh.cpp:2204`) | `T_start`/`T_stop` + `set_run_span` ramp | aligned (fixed) |
  | Ramp formula      | `delta = (ntimestep-beginstep)/(endstep-beginstep)`, `t_target = t_start + delta·(t_stop-t_start)` (`fix_nh.cpp:2206-2209`) | identical; `delta` clamped to `[0,1]` | aligned |
  | Chain length      | `mtchain` default 3 (`fix_nh.cpp:78`); full M-chain `nhc_temp_integrate()` | single chain (`xi_` scalar)         | **documented divergence** — see below |
  | `drag`            | optional empirical drag, default 0 (`fix_nh.cpp:75`); `tdrag_factor = 1 - dt·t_freq·drag/nc_tchain` (`fix_nh.cpp:692`) | not supported                       | **documented divergence** — see below |
  | DOF count         | `tdof = 3N − extra_dof` (COM removed)               | `n_dof_global_ = 3N − 3`, cached at `build()` | aligned |

**Chain-length / `drag` divergence (deliberate, source-justified).**
LAMMPS `FixNH` carries an M-link Nosé-Hoover *chain* (`mtchain`,
default 3) plus an empirical `drag` factor, both exercised by
`nhc_temp_integrate()`. `cpu::md::NoseHoover` is deliberately the
classical *single-chain* Nosé-Hoover thermostat (one scalar `xi_`):
it is the simplest correct canonical-ensemble thermostat and is kept
as a lightweight option. The full LAMMPS-parity M-chain thermostat
(`mtchain` default 3, `drag` default 0, per-link `tdrag_factor`
matching `fix_nh.cpp::nhc_temp_integrate`) already exists in the
sibling component `cpu::md::NoseHooverNH` (its `Config::mtchain` /
`Config::drag` fields). Re-implementing the M-chain here would
duplicate that code with no new capability. Verdict: **accepted
divergence** — callers needing LAMMPS `tchain`/`drag` parity use
`NoseHooverNH` (`fix npt`/`fix nvt`-with-chains); `NoseHoover`
remains the single-chain form. The single-chain thermostat still
samples the correct canonical ensemble (Martyna et al. 1992 §II);
the M-chain only improves ergodicity for stiff few-DOF systems.
~~~~

**[48]** `include/atomiverse/cpu/dynamics/nose_hoover.h`

~~~~text
@brief Interpolate the live thermostat setpoint for `step`,
       mirroring LAMMPS `fix_nh.cpp::compute_temp_target()`.
       Returns `T_start_` when no ramp is active.
~~~~

**[49]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
@file cpu/dynamics/nose_hoover_nh.h
@brief CPU port of LAMMPS FixNH: `fix npt` (thermostat and barostat,
       optional temperature ramp), `fix nph` (barostat only) or
       `fix nvt` (thermostat only); the barostat isotropic or per-axis.
~~~~

**[50]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
Trotter splitting per timestep `dt`. The outer-NHC pair runs
baro-then-atoms on the front half and atoms-then-baro on the back
half — required for symmetric Trotter and matches LAMMPS
`fix_nh.cpp::initial_integrate` / `final_integrate` ordering:
~~~~

**[51]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
Reference: LAMMPS `src/fix_nh.cpp` (github.com/lammps/lammps,
release 22 Jul 2025). Atomiverse implements the same MTK scheme;
each helper maps to a `FixNH` method:

  | Atomiverse (this class)        | LAMMPS `FixNH` (`src/fix_nh.cpp`) |
  |--------------------------------|-----------------------------------|
  | `build()` (Q/W mass init)      | `FixNH::setup()`                  |
  | `launch()` initial_integrate   | `FixNH::initial_integrate()`      |
  | `launch()` final + end_of_step | `FixNH::final_integrate()`        |
  | `nhc_atoms_half()`             | `FixNH::nhc_temp_integrate()`     |
  | `nhc_baro_half()`              | `FixNH::nhc_press_integrate()`    |
  | `update_eps_dot()`             | `FixNH::nh_omega_dot()`           |
  | `scale_v_by_baro()`            | `FixNH::nh_v_press()`             |
  | `kick_v_by_force()`            | `FixNH::nve_v()` (+ `nve_x()`)    |
  | `propagate_x_and_box()`        | `FixNH::nve_x()` + `FixNH::remap()`|
~~~~

**[52]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
@brief Interpolate the live thermostat setpoint for `step`,
       mirroring LAMMPS `fix_nh.cpp::compute_temp_target()`.
       Updates `T_live_` and `kT_`.
~~~~

**[53]** `include/atomiverse/cpu/dynamics/nve_limit.h`

~~~~text
@file cpu/dynamics/nve_limit.h
@brief CPU velocity-Verlet integrator with a per-step displacement
       (distance) cap. LAMMPS-equivalent `fix nve/limit`
       (`lammps/src/fix_nve_limit.cpp`).
~~~~

**[54]** `include/atomiverse/cpu/dynamics/nve_limit.h`

~~~~text
Mirrors LAMMPS `fix nve/limit xmax` (`lammps/src/fix_nve_limit.cpp`):
standard velocity-Verlet, but after every `v += dtfm*f` kick a
per-atom check caps the per-step displacement so `|v|·dt <= xmax` --
i.e. `xmax` is a **maximum distance moved per step** [run distance units], NOT a
velocity. If exceeded, `v` is rescaled (direction-preserving) so the
step displacement equals exactly `xmax`. The cap runs in BOTH halves
of the integrator (after the initial half-kick AND after the final
half-kick), guaranteeing that no atom moves more than `xmax` in any
single step.

Per-parameter audit verdict against the verbatim LAMMPS source:

| Aspect | LAMMPS `fix nve/limit` | `NVELimit` | Verdict |
|---|---|---|---|
| `xmax` meaning | max distance moved per step [distance unit]; `init()`: `vlimitsq = (xlimit/dtv)^2` (`fix_nve_limit.cpp` L66) | `vmax = xmax_/dt_`, `vmax_sq = vmax*vmax` | ALIGNED — `xmax` is a distance; the cap is `|v|·dt <= xmax`, equivalently `|v| <= xmax/dt`. |
| Cap norm | Euclidean: `vsq = v·v`; `if (vsq > vlimitsq)` (L105-112, L168-175) | `vsq = vx²+vy²+vz²`; `if (vsq > vmax_sq)` | ALIGNED — vector L2 norm, not per-component. |
| Rescale | `scale = sqrt(vlimitsq/vsq); v *= scale` | `s = vmax/sqrt(vsq); v *= s` | ALIGNED — `vmax/sqrt(vsq) == sqrt(vmax²/vsq) == sqrt(vlimitsq/vsq)`. |
| Both halves | cap applied in `initial_integrate()` AND `final_integrate()` (L83-143, L147-198) | cap applied in both `initial_integrate` and `final_integrate` branches | ALIGNED — verified in `nve_limit.cpp` and in `regressions/md/nve-limit`. |
| `xmax` default | required (`narg != 4` → error, L35) | required ctor arg, no default | ALIGNED — Atomiverse keeps it required. |
| Argument order | `fix nve/limit xmax` (timestep is global) | ctor `(dt, xmax)` | ALIGNED (semantic) — `dt` mirrors the global `timestep`; `xmax` is the lone `fix`-line argument. |
~~~~

**[55]** `include/atomiverse/cpu/dynamics/nvt_sllod.h`

~~~~text
`temperature_K` is the thermostat target, `tau_fs` is LAMMPS `Tdamp`
(100 fs in the mechanical protocol), `dt_fs` is the timestep, and
`rate_per_fs` is the engineering rate. `direction` is the Voigt index
0..5 (`x y z yz xz xy`). `tchain` is the Nosé–Hoover chain length
(LAMMPS `tchain`; `fix nvt/sllod` defaults it to 1, `fix_nvt_sllod.cpp`).
~~~~

**[56]** `include/atomiverse/cpu/dynamics/velocity_verlet.h`

~~~~text
Mirrors LAMMPS `fix nve` (`lammps/src/fix_nve.cpp`), the parameter-free
plain velocity-Verlet integrator. Per-parameter audit verdict against
the verbatim LAMMPS source:

| Aspect | LAMMPS `fix nve` | `VelocityVerlet` | Verdict |
|---|---|---|---|
| Parameters | none — uses the global `timestep` | `dt` ctor arg | ALIGNED — `dt` mirrors the global LAMMPS `timestep`; LAMMPS reads it per-fix via `update->dt`. |
| Half-kick | `init()`: `dtf = 0.5*dt*ftm2v`; `initial_integrate()`: `v += dtfm*f`, `x += dtv*v`; `final_integrate()`: `v += dtfm*f` (`fix_nve.cpp` L59, L89-94, L132-135) | `dtf = 0.5*dt_*ftm2v` (the run's `ctx.runtime.units.velocity_impulse.scale()`); `dtfm = dtf/mass`; same kick split | ALIGNED — identical formula and integrate-half split. |
| Unit conversion | `force->ftm2v` folded into `dtf` | the run's `ftm2v` folded into `dtf` | ALIGNED — the same `force->ftm2v` of the selected `units` style. |
~~~~

**[57]** `include/atomiverse/cpu/frame/box.h`

~~~~text
@brief Cartesian bounds of a fractional parallelepiped, including tilt.
Derived from the eight corners, as in LAMMPS Domain::bbox.
@param lo Lower fractional bounds (dimensionless).
@param hi Upper fractional bounds (dimensionless).
@return Cartesian lower and upper bounds [Angstrom].
~~~~

**[58]** `include/atomiverse/cpu/io/forcefield_coeffs.h` (was `include/atomiverse/cpu/io/lammps_coeffs.h`)

~~~~text
Reads the style/coefficient command subset that a data-file companion
carries (`bond_coeff` / `angle_coeff` / `dihedral_coeff` / `pair_coeff`
plus their `*_style` declarations and `special_bonds`). Values stay in the
file's own LAMMPS `units` style (a coefficient file does not state it:
run the system with `Driver::set_units` of that style); only angles are
taken from degrees to radians, as LAMMPS does internally.
~~~~

**[59]** `include/atomiverse/cpu/longrange/grid_remap.h`

~~~~text
Ported from LAMMPS `src/KSPACE/remap.cpp` (`remap_3d`,
`remap_3d_create_plan`, `remap_3d_collide`) and `src/pack.h` (`pack_3d`,
`unpack_3d`, `unpack_3d_permute1_n`, `unpack_3d_permute2_n`), checkout
e8c4c278a8: the point-to-point plan with non-blocking sends.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[60]** `include/atomiverse/cpu/longrange/grid_remap.h`

~~~~text
Not ported: the collective (`MPI_Alltoallv`) plan and the caller-provided
scratch (`memory = 0`); the plan owns its scratch. LAMMPS duplicates the
communicator per plan; this plan takes a tag instead, which is enough
because every exchange completes before the next one starts and messages
between one pair of ranks do not overtake.
~~~~

**[61]** `include/atomiverse/cpu/longrange/pencil_fft.h`

~~~~text
Ported from LAMMPS `src/KSPACE/fft3d.cpp` (`fft_3d`,
`fft_3d_create_plan`, `bifactor`), checkout e8c4c278a8: three sets of 1-D
FFTs, each on pencils that hold the whole transform axis, joined by
`remap_3d` plans (`GridRemap`) that permute the storage so the next axis
is the contiguous one; ranks are split over the two non-transformed axes
by `bifactor`.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[62]** `include/atomiverse/cpu/longrange/pppm.h`

~~~~text
Coulomb interactions are split ("Ewald splitting") into a short-ranged part
summed atom by atom and a smooth long-ranged part evaluated on a regular
grid — the **mesh**. PPPM (particle–particle particle–mesh) spreads each
charge onto the mesh points near it, solves the smooth part in **reciprocal
space** (the Fourier picture of the periodic cell, where that part needs
only a few terms), and interpolates the result back onto the atoms as a
force. The **FFT** (fast Fourier transform) is what moves the mesh between
the two pictures; **FFTW** is the library that provides the 1-D
transforms, r2c/c2r being its real→complex / complex→real ones.
**MPI** (Message Passing Interface) runs the job as `nprocs` processes
called **ranks**, numbered `0 … nprocs-1`. A **brick** is the block of
mesh points one rank owns under the spatial domain decomposition — the
ranks laid out as a 3-D grid, the **Cartesian communicator** — ringed by
the **ghost** layers that its owned atoms' stencils reach and its
neighbours also write into; **reverse_comm** sums those ghosts back into
their owners and **forward_comm** refills them from the owners afterwards.
A **pencil** is a block of whole mesh lines along one axis; the
distributed FFT (`PencilFft`, the LAMMPS `fft_3d` port) transforms one
axis at a time on pencils along it and moves the data between pencil
layouts, and between bricks and pencils, with a **remap** (a plan-based
point-to-point exchange between overlapping ranks, LAMMPS `remap_3d`).
Forces are **ik** differentiation, the LAMMPS `pppm` default: the mesh
potential's Cartesian gradient is i·k·G(k)·ρ̂(k), inverse-transformed, and
gathered with the same B-spline θ that spread the charge.
~~~~

**[63]** `include/atomiverse/cpu/longrange/pppm.h`

~~~~text
── Grid-exchange plan types (LAMMPS `Grid3d` + `remap_3d` port) ──
~~~~

**[64]** `include/atomiverse/cpu/longrange/pppm.h`

~~~~text
Multi-rank pencil FFT (LAMMPS `fft_3d` port), built at the first
multi-rank solve and rebuilt when the mesh, the bricks, the rank count
or the FFT group changes.
~~~~

**[65]** `include/atomiverse/cpu/longrange/pppm.h`

~~~~text
── Plan-based mesh-ghost exchanges (LAMMPS `Grid3d` port) ──
~~~~

**[66]** `include/atomiverse/cpu/minimize/minimize.h`

~~~~text
LAMMPS src/min.cpp Min::setup → Output::setup, e8c4c278a8
(Copyright (2003) Sandia Corporation, GPL-2.0-only): the initial
state is written as step 0; iteration s then ends at completed
iteration s + 1 (`ntimestep = ++update->ntimestep` in iterate()).
~~~~

**[67]** `include/atomiverse/cpu/neighbor/cell_list.h`

~~~~text
Cartesian bins and distance-pruned stencils over explicit Frame rows.
Comm supplies periodic ghost coordinates; the index never wraps coordinates
or manufactures images. Owned rows are centres, ghosts are neighbours.
DD subdomain bounds are fractional; the grid is their Cartesian bounding
box padded by the greater of neighbor reach and communication shell.
Thread-owned row arenas and full-to-half derivation follow LAMMPS
src/OPENMP/npair_bin_omp.cpp, src/npair_halffull.cpp,
src/nbin_standard.cpp, src/nstencil_bin.cpp and src/npair_bin.cpp,
e8c4c278a8. Copyright (2003) Sandia
Corporation. Under Contract DE-AC04-94AL85000, the U.S. Government retains
certain rights. Distributed under the GNU General Public License.
~~~~

**[68]** `include/atomiverse/cpu/neighbor/neighbor_list.h`

~~~~text
`NeighborList` mirrors the LAMMPS `neighbor` command (Verlet skin) and
the `neigh_modify` keywords. Audited against `lammps/src/neighbor.cpp`
(`stable` branch) — the rebuild gate replicates `Neighbor::decide()`
(neighbor.cpp:2360) and the displacement test replicates
`Neighbor::check_distance()` (neighbor.cpp:2390).

| LAMMPS keyword            | `NeighborList`            | Default        | Verdict |
|---------------------------|---------------------------|----------------|---------|
| `neighbor skin style`     | `skin` ctor arg [length]  | style default  | aligned: a negative skin takes the default `units <style>` sets (`Update::set_units`: lj 0.3, real/metal/electron 2.0, si 0.001, cgs/micro/nano 0.1) |
| `neigh_modify every N`    | `every` ctor arg          | `1`            | aligned |
| `neigh_modify delay M`    | `delay` ctor arg          | `0`            | aligned: LAMMPS defaults `delay = 0` (`src/neighbor.cpp:122`, e8c4c278a8). A deferred check is not safe for MD either: a bead that moves more than half the skin inside the delay window meets partners the list does not hold, and their force switches on mid-range (measured: a DPD fluid at dt = 0.04 τ heats from T* = 1 to 13 in 2 τ under `delay 10`, and holds T* = 1 under `delay 0`) |
| `neigh_modify check yes/no` | `check` ctor arg (bool) | `true` (= `yes`) | aligned — see below |
| `neigh_modify one N`      | (not exposed)             | —              | **documented divergence**: Atomiverse's neighbor storage is a growable CSR arena (`PairList::neighbors` is a `std::vector<int>`, the xtensor CSR rows grow via `ensure_at_least`). `one` is purely a LAMMPS allocation bound; with a growable arena it has no semantic effect, so no false parameter is introduced. |
| `neigh_modify binsize`    | (not exposed)             | —              | **documented divergence**: the `CellList` strategy derives its cell size internally from `cutoff + skin`. LAMMPS exposes `binsize` to tune the binned-neighboring bin; Atomiverse's internal sizing makes it unnecessary, so the `bin` style is not exposed. |

**Rebuild gate** — `Neighbor::decide()` is, verbatim:
```
  ago++;
  if (ago >= delay && ago % every == 0) {
    if (build_once) return 0;
    if (dist_check == 0) return 1;   // check no  → unconditional rebuild
    return check_distance();          // check yes → displacement-gated
  } else return 0;
```
`NeighborList::decide_reneighbor()` is that function (LAMMPS `nflag`),
plus one gate LAMMPS expresses as `box_change` on fixes that edit the
cell without moving atoms: a lattice-vector change larger than the
skin, a halo-pad change, or a subdomain change rebuilds immediately.
A Berendsen rescaling smaller than the skin does not — the affine
coordinate change is visible to `check_distance`, whose trigger shrinks
by the box-corner motion since the last build (LAMMPS `boxcheck`,
`core/neighbor_check.h`), and
`CellList::build` still resizes bins from the live box when a rebuild
runs. MD Verlet calls this from `Runtime::step` and then either
`forward_comm` or `exchange+sort+borders+launch()` (build).
`launch()` always rebuilds; Runtime owns the decision to invoke it.
Per-consumer half/full requests and derived half lists follow LAMMPS
src/neigh_request.h and src/npair_halffull.cpp,
a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b. Copyright (2003) Sandia
Corporation. Under Contract DE-AC04-94AL85000, the U.S. Government retains
certain rights. Distributed under the GNU General Public License.
~~~~

**[69]** `include/atomiverse/cpu/neighbor/neighbor_list.h`

~~~~text
Rebuild cadence mirrors LAMMPS `neigh_modify every N delay M check yes/no`:
with `check yes` (default) the Verlet list is re-enumerated only when
`ago >= delay` *and* `ago % every == 0` *and* the max-displacement skin
check fires; with `check no` the displacement test is skipped and the
list rebuilds on *every* `every`/`delay`-eligible step. Between rebuilds
the stored CSR is reused verbatim. Runtime calls `decide_reneighbor`
and invokes `launch()` only when rebuilding; the decision scans owned
positions only when cadence permits.
Defaults: `every=1`, `delay=0`, `check=true` (`check yes`), LAMMPS
e8c4c278a8's defaults (see the table above).
~~~~

**[70]** `include/atomiverse/cpu/neighbor/neighbor_list.h`

~~~~text
@param cutoff Interaction cutoff [Angstrom].
@param skin Verlet skin width [length]. Negative = the LAMMPS
       default of the run's `units` style (lj 0.3, real/metal 2.0, ...;
       `units::UnitSystem::skin`), applied by the driver.
@param every Attempt rebuild at most every N steps (LAMMPS `neigh_modify
       every`; default 1 reproduces LAMMPS's built-in default).
@param delay Skip displacement check for this many steps after a rebuild
       (LAMMPS `neigh_modify delay`; default 0 reproduces LAMMPS).
@param check Displacement-gated rebuild (LAMMPS `neigh_modify check`;
       default `true` = `check yes`). `false` (= `check no`) skips the
       skin displacement test, so the list rebuilds on every
       `every`/`delay`-eligible step — matching `dist_check == 0` in
       `Neighbor::decide()` (neighbor.cpp:2373, `return 1`).
~~~~

**[71]** `include/atomiverse/cpu/neighbor/pair_list.h`

~~~~text
Shifted-ghost displacement contract follows LAMMPS src/npair_bin.cpp and
src/comm_brick.cpp, checkout a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Copyright (2003) Sandia Corporation. Under Contract DE-AC04-94AL85000,
the U.S. Government retains certain rights. Distributed under the
GNU General Public License (GPL-2.0-only).
~~~~

**[72]** `include/atomiverse/cpu/potentials/angle_charmm.h`, `src/cpu/potentials/angle_charmm.cpp`

~~~~text
@brief CHARMM angle and Urey–Bradley spring.
Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
(e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
~~~~

**[73]** `include/atomiverse/cpu/potentials/angle_cosine.h`

~~~~text
Port of LAMMPS `src/MOLECULE/angle_cosine.cpp` (Sandia, GPL; checkout
SHA e8c4c278a8). The per-tuple law is `core/angle_cosine.h`, shared with
`cuda::AngleCosine`.
~~~~

**[74]** `include/atomiverse/cpu/potentials/angle_cosine_squared.h`

~~~~text
@file cpu/potentials/angle_cosine_squared.h
@brief LAMMPS cosine/squared angle potential.
Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
Copyright (2003) Sandia Corporation. GNU General Public License.
~~~~

**[75]** `include/atomiverse/cpu/potentials/angle_fourier.h`, `src/cpu/potentials/angle_fourier.cpp`, `src/cuda/potentials/angle_fourier.cu`

~~~~text
@brief Fourier bending on two minimum-image legs.
Port of LAMMPS src/EXTRA-MOLECULE/angle_fourier.cpp and src/angle.cpp
(c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
~~~~

**[76]** `include/atomiverse/cpu/potentials/eam.h`

~~~~text
Density/embedding communication algorithm ported from LAMMPS
`src/MANYBODY/pair_eam.h` and `src/OPENMP/pair_eam_omp.cpp`, checkout `a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. Distributed under the GNU General
Public License (GPL-2.0-only).
~~~~

**[77]** `include/atomiverse/cpu/potentials/internal/tip4p_sites.h`

~~~~text
Resolve H partners once per neighbor build: a rebuild is the only
point where exchange / atom sort / borders renumber rows, and a sort
keeps the row count, so the count alone cannot detect it (LAMMPS
src/MOLECULE/pair_lj_cut_tip4p_cut.cpp resets hneigh when
neighbor->ago == 0). M-site coordinates are always refreshed.
~~~~

**[78]** `include/atomiverse/cpu/potentials/sw.h`, `src/cpu/potentials/sw.cpp`

~~~~text
Thread-owned force buffers and short-neighbor traversal ported from LAMMPS
`src/OPENMP/pair_sw_omp.cpp` and fused radial/angular coefficients from
`src/MANYBODY/pair_sw.cpp`, checkout
`a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. Distributed under the GNU General
Public License (GPL-2.0-only).
~~~~

**[79]** `include/atomiverse/cpu/record/mrec_recorder.h`

~~~~text
**Step convention (LAMMPS `dump`).** A frame's `step` is the number of
completed MD steps and the frame holds the state after exactly that many
steps (LAMMPS `update->ntimestep`, src/verlet.cpp `Verlet::run`). At the
start of every run `setup_output` writes the current state when its step
is a multiple of `freq` (LAMMPS `Output::setup`); the end_of_step launch
of the step with zero-based index `ctx.step` writes step `ctx.step + 1`
when that is a multiple of `freq` (LAMMPS `Output::write`). A step is
never written twice (LAMMPS `last_dump`). So a fresh `n`-step run at
`freq` writes steps `0, freq, 2*freq, …` up to and including `n` — a
10-step run at freq 5 writes steps 0, 5 and 10 — and continued
`run(cpu::Frame&, …)` calls extend the same step axis without repeating
the boundary step. (@see cpu::XyzRecorder, cpu::Thermo — same
convention.)
~~~~

**[80]** `include/atomiverse/cpu/record/xyz_recorder.h`

~~~~text
**Step convention (LAMMPS `dump`).** A frame's step (the `step` meta in
its comment line) is the number of completed MD steps and the frame holds
the state after exactly that many steps (LAMMPS `update->ntimestep`,
src/verlet.cpp `Verlet::run`). At the start of every run `setup_output`
writes the current state when its step is a multiple of `freq` (LAMMPS
`Output::setup`); the end_of_step launch of the step with zero-based
index `ctx.step` writes step `ctx.step + 1` when that is a multiple of
`freq` (LAMMPS `Output::write`); a step is never written twice (LAMMPS
`last_dump`). The completed-step count is cumulative across chunked
`run(frame, …)` calls on the same frame, which continue one trajectory
(@see cpu::md::MD::run). So a fresh `n`-step run at
`freq` writes the steps `0, freq, 2*freq, …` up to and including `n` —
a 10-step run at freq 5 writes 3 frames (steps 0, 5 and 10).
`cpu::minimizer::Minimize` follows the same convention per iteration
and also writes the final state, off cadence, when a criterion stops it
early (`final_output`, LAMMPS `Min::run`). In a single-pass
`cpu::Evaluate` (LAMMPS `run 0`) the pass writes its state as step
`ctx.step` whatever the cadence.
~~~~

**[81]** `include/atomiverse/cuda/asynchronous/async_consumer.cuh`

~~~~text
**Step convention (LAMMPS `dump`).** A capture's step is the number of
completed steps (LAMMPS `update->ntimestep`) and the frame is the state
after exactly that many steps. With `frequency() = N` a consumer
receives the run's initial state when its step is a multiple of N
(`setup_output`, LAMMPS `Output::setup`) and the state after every N-th
completed step; a step is never delivered twice (LAMMPS `last_dump`), so
`run(frame, 4); run(frame, 4)` at N = 2 delivers 0, 2, 4, 6, 8. Under
`cuda::minimizer::Minimize` a step is an iteration and a minimization that
stops early also delivers its final state (`final_output`, LAMMPS
`Min::run`). LAMMPS src/output.cpp / src/min.cpp, e8c4c278a8.
~~~~

**[82]** `include/atomiverse/cuda/driver/backend.cuh`

~~~~text
── rRESPA (LAMMPS src/respa.cpp), single GPU ──
Level of every op (`ATV::md::respa_op_levels`), the step's events
and the per-level device stores; compiled at component build.
~~~~

**[83]** `include/atomiverse/cuda/dynamics/distance_constraints.cuh`

~~~~text
SHAKE predicts constraint forces at post_force, as in LAMMPS
src/RIGID/fix_shake.cpp (FixShake::setmask, e8c4c278a8).
Before Verlet it corrects residual drift from velocity changes.
RATTLE also snapshots the reference bonds before the drift, projects
positions after it and removes bond-direction velocities after the kick.
A cluster that does not converge within `max_iter` sweeps raises
`ForceFault::kConstraint` (the CPU twin throws): the run freezes at that
step and its retrieve throws. Graph-capturable.
~~~~

**[84]** `include/atomiverse/cuda/dynamics/fix_efield.cuh`

~~~~text
Port of the constant-field charge term of LAMMPS `src/fix_efield.cpp`
(`FixEfield::post_force`), checkout SHA e8c4c278a8. LAMMPS: Copyright
(2003) Sandia Corporation, GNU General Public License.
~~~~

**[85]** `include/atomiverse/cuda/dynamics/init.cuh`

~~~~text
CUDA sibling of `cpu::md::ZeroLinearMomentum` (`cpu::md::ZeroMomentum`
alias). Mirrors LAMMPS `fix momentum N linear 1 1 1`
(`velocity.cpp:738`): subtracts `P_cm / M_tot` from every atom's
velocity so the net translational drift stays zero — required on
stages 2/3/4 of the MSU PE protocol where Langevin + NPT coupling
otherwise lets the COM walk away.
~~~~

**[86]** `include/atomiverse/cuda/dynamics/nose_hoover_nh.cuh`

~~~~text
@file cuda/dynamics/nose_hoover_nh.cuh
@brief CUDA port of LAMMPS FixNH: `fix npt`, `fix nph` (`tau_T == 0`,
       thermostat off) or `fix nvt` (`tau_P == 0`, barostat off).
~~~~

**[87]** `include/atomiverse/cuda/dynamics/nose_hoover_nh.cuh`

~~~~text
@see cpu::md::NoseHooverNH for the CPU reference + full algorithm
     documentation block.
@see LAMMPS `fix_nh.cpp` lines 2541-2569 (`mtk_term1` / `mtk_term2`).
~~~~

**[88]** `include/atomiverse/cuda/longrange/pme.cuh`

~~~~text
One build fixes the FFT dimensions (chosen from `grid_spacing` and the
build-time cell), the spline order, α and the atom set; changing any of
them requires a rebuild. The cell may change between steps (NPT, deform):
every kernel reads the published device `Box` (geometry, volume and the
normalization derived from it), and the influence/virial coefficient
tables, at fixed device addresses, remember the `Box::revision` they were
computed for; the captured graph recomputes them in stream order when the
revision moves. A box change therefore needs neither graph recapture nor
new FFT plans. The mesh is NOT re-chosen when the cell
changes (LAMMPS `PPPM::setup` keeps `nx_pppm` and rebuilds only the
Green's function), so the grid spacing and the reciprocal error drift
with the box.
~~~~

**[89]** `include/atomiverse/cuda/potentials/angle_cosine.cuh`

~~~~text
Port of LAMMPS `src/MOLECULE/angle_cosine.cpp` (Sandia, GPL; checkout
SHA e8c4c278a8). Same per-tuple law as `cpu::AngleCosine`
(`core/angle_cosine.h`). CUDA-free header.
~~~~

**[90]** `include/atomiverse/cuda/potentials/angle_cosine_squared.cuh`, `src/cuda/potentials/angle_cosine_squared.cu`

~~~~text
Port of LAMMPS src/MOLECULE/angle_cosine_squared.cpp and src/angle.cpp
(c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
~~~~

**[91]** `include/atomiverse/portable/potentials/pair_lj_cut.h` (was `include/atomiverse/kokkos/potentials/pair_lj_cut.h`)

~~~~text
Algorithm and launch transplanted from LAMMPS
`src/KOKKOS/pair_lj_cut_kokkos.cpp` (`compute_fpair`, `compute_evdwl`,
coefficient pack in `init_one` via `src/pair_lj_cut.cpp`) and the host
path of `pair_compute` in `src/KOKKOS/pair_kokkos.h`
(`Kokkos::parallel_reduce(inum, ...)`, `NEIGHFLAG=HALF`, newton on).
Checkout `e8c4c278` (2026-09-22), read at
`/nobackup/proj/disk/teoroo/personal/jicli594/work/lammps/src/src/KOKKOS/`.
Not a verbatim dump: one half-list kernel, no ghost exchange, no device
execution space. Public API is ATV-native.

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[92]** `include/atomiverse/potentials/class2/terms.h`

~~~~text
Ports of the per-tuple bodies of LAMMPS src/CLASS2/{bond,angle,dihedral,
improper}_class2.cpp and of the 9-6 repulsion of pair_lj_class2*.cpp at
e8c4c278a8, restated over internal coordinates. Each bonded law takes the
minimum-image leg vectors of one tuple and returns its energy and the force
on the far atom of every leg; the near atom of a leg takes the opposite
force and the leg contributes d ⊗ f to the virial. A NaN energy marks a
degenerate geometry the caller reports.

Coefficient rows hold std::array members: an nvcc translation unit that
calls these laws compiles with `--expt-relaxed-constexpr`.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.
~~~~

**[93]** `python/src/atomiverse/montecarlo.py`

~~~~text
Units
-----
Equilibrium MC uses the selected LAMMPS ``units_style`` for temperature,
pressure, chemical potential, mass, displacement, volume and energy.
The ``units=`` argument selects the style, with the default taken from
``atomiverse.units_style()`` (initially reduced ``lj``). For example,
``metal`` uses K, bar, eV, g/mol and Å. Pressure is positive in compression.
Chemical potential
includes the ideal part. Kinetic rates and the KMC clock use ps-based
units regardless of the Frame unit style.
~~~~

**[94]** `src/core/lj_type_table.cpp`

~~~~text
Ported from LAMMPS `PairLJCut::init_one` (`src/pair_lj_cut.cpp`),
`PairLJCutCoulLong::init_one` / `coeff` (`src/KSPACE/pair_lj_cut_coul_long.cpp`)
and `Pair::mix_energy` / `Pair::mix_distance` (`src/pair.cpp`), LAMMPS
checkout `e8c4c278a8`:

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  LAMMPS development team: developers@lammps.org

  Copyright (2003) Sandia Corporation.  Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software.  This software is distributed under
  the GNU General Public License.
~~~~

**[95]** `src/core/pppm_accuracy.cpp`

~~~~text
Port of LAMMPS `src/KSPACE/pppm.cpp` (`acons`, `init`,
`set_grid_global`, `factorable`, `compute_df_kspace`,
`estimate_ik_error`, `adjust_gewald`, `newton_raphson_f`, `derivf`,
`final_accuracy`) and `src/kspace.cpp` (`two_charge`, `lamda2xT`,
`x2lamdaT`), checkout e8c4c278a8. LAMMPS: Copyright (2003) Sandia
Corporation. GPL-2.0-only. Scope and deviations: core/pppm_accuracy.h.
~~~~

**[96]** `src/cpu/asynchronous/async_consumer.cpp`

~~~~text
LAMMPS src/output.cpp Output::setup, e8c4c278a8. Copyright (2003)
Sandia Corporation. GPL-2.0-only: the current state when its step is
on cadence, never a step twice (`last_dump`).
~~~~

**[97]** `src/cpu/asynchronous/async_consumer.cpp`

~~~~text
LAMMPS src/min.cpp Min::run, e8c4c278a8: a minimization stopped
before MAXITER outputs its final state, unless already written.
~~~~

**[98]** `src/cpu/communication/atom_pack.cpp`

~~~~text
The forward and border gather/scatter follow LAMMPS AtomVec
(src/atom_vec.cpp, e8c4c278a8), adapted to Atomiverse's column storage.
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. Distributed under the GNU General
Public License (GPL-2.0-only).
~~~~

**[99]** `src/cpu/communication/comm_brick.cpp`

~~~~text
Algorithm and communication structure transplanted from LAMMPS
`src/comm_brick.cpp` (`CommBrick::forward_comm` / `reverse_comm` /
`exchange` / `borders`, checkout `970d4ba`, 2026-08-27). Structural
reimplementation over a private `comm::Halo` swap table — not a
verbatim dump. Public API is ATV-native (`cpu::Comm`).
~~~~

**[100]** `src/cpu/communication/comm_brick.cpp`

~~~~text
Fractional slab selection and local periodic-image copies follow
LAMMPS src/comm_brick.cpp, checkout
a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[101]** `src/cpu/communication/comm_brick.cpp`

~~~~text
LAMMPS `CommBrick::borders` shape, one swap at a time on tag 0: count
`Sendrecv`, standing `Irecv` from `recvproc`, pack, blocking `MPI_Send`
into `sendproc`, `Wait`, unpack. `Swap::recvproc` is the *opposite* face's
neighbour, so this rank's swap `s` is answered by the partner's swap `s`
— one message per pair per swap, which is what makes the literal tag 0
legal here, `dims[d] == 2` (both faces the same rank) included.
~~~~

**[102]** `src/cpu/communication/comm_brick.cpp`

~~~~text
LAMMPS `CommBrick::forward_comm` (`src/comm_brick.cpp:485`), one swap
at a time on tag 0: standing receive, pack, blocking `MPI_Send`, wait
— no send-side `Isend`/`Waitall` (that Waitall was the measured Comm
wall at 256 ranks).
~~~~

**[103]** `src/cpu/communication/comm_brick.cpp`

~~~~text
Mirror of `forward_comm` (LAMMPS `CommBrick::reverse_comm`,
`src/comm_brick.cpp:545`): walk the table backwards one swap at a
time, standing receive from `sendproc` — whoever holds the owners I
gave ghosts to — while the ghost accumulators go back to `recvproc`.
Deepest hop first: a shallower swap re-ships ghost forces the deeper
one just folded in. Tag 0, for the same self-matching reason as the
forward pass.
~~~~

**[104]** `src/cpu/communication/comm_brick.cpp`

~~~~text
LAMMPS `CommBrick::forward_comm(Fix*)` (src/comm_brick.cpp:1078):
sequential per swap, tag 0 — the same self-matched exchange the
position halo runs (see `Swap::recvproc`).
~~~~

**[105]** `src/cpu/communication/domain.cpp`

~~~~text
Algorithm and communication structure transplanted from LAMMPS
`src/domain.cpp` / `src/comm.cpp` / `src/procmap.cpp` (checkout `78a7ddf`,
2026-08-25). Public API is ATV-native.

Triclinic fractional partitions ported from LAMMPS src/domain.cpp,
checkout a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.

Single-rank tag map reuse follows LAMMPS src/atom_map.cpp, Atom::map_set,
checkout e8c4c278a8599165a0321ebfcb4e4046ef79ad79.

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License (GPL-2.0-only).
~~~~

**[106]** `src/cpu/communication/halo.cpp`

~~~~text
Algorithm transplanted from LAMMPS `src/comm_brick.cpp` sendlist
(checkout `970d4ba`). Triclinic fractional slabs and periodic self copies
follow src/comm_brick.cpp at a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Nonperiodic reach follows CommBrick::setup, src/comm_brick.cpp at e8c4c278a8.
Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[107]** `src/cpu/communication/halo.cpp`

~~~~text
Forwarding round — LAMMPS `CommBrick::setup` slab
bounds for `ineed >= 2` (`src/comm_brick.cpp`).
~~~~

**[108]** `src/cpu/communication/rebalance.cpp`

~~~~text
Algorithm transplanted from LAMMPS `src/balance.cpp` (`balance dynamic xyz`,
checkout `78a7ddf`).

Fractional triclinic histogram coordinates follow LAMMPS src/balance.cpp,
checkout a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.

Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[109]** `src/cpu/driver/runtime.cpp`

~~~~text
@file cpu/driver/runtime.cpp
@brief cpu::Runtime implementation. Plan dispatch + component lifecycle;
       DD / device / analysis state lives in the composed sub-runtimes.
Communication/sort scheduling follows LAMMPS src/verlet.cpp,
a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b. Copyright (2003) Sandia
Corporation. Under Contract DE-AC04-94AL85000, the U.S. Government retains
certain rights. Distributed under the GNU General Public License.
~~~~

**[110]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS `Neighbor::check_distance` ends in an
`MPI_Allreduce(&flag, &flagall, 1, MPI_INT, MPI_MAX, world)`
(`src/neighbor.cpp`): the reneighbour decision is collective, because
the displacement trigger is a per-rank quantity. A rank-local flag
deadlocks the step — the ranks that decided `true` enter
exchange/borders while the rest post the refresh pattern, and the two
message shapes never match.
~~~~

**[111]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS Neighbor::decide: a fix's next_reneighbor is honoured before
the delay/every/check cadence (src/neighbor.cpp, SHA e8c4c278a8).
~~~~

**[112]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS Domain::pbc before Comm::exchange (src/verlet.cpp,
a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b). Copyright (2003)
Sandia Corporation. GPL-2.0-only. Migration and explicit periodic
ghost construction require owned rows in the primary cell. CellList
then bins Cartesian owner/image rows without applying another image.
Without either consumer, preserve molecular cluster coordinates.
Line-search trials retain the optimizer's coordinates.
~~~~

**[113]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS Verlet::setup (src/verlet.cpp): pbc + exchange + borders +
neighbor->build before the run loop, on every rank count, so the first
force sees wrapped owned rows and the first nflag==0 step can
forward_comm. Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[114]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS Min::energy_force (src/min.cpp): nflag XOR on comm around
the force evaluation; reverse_comm if newton. GPL-2.0-only.
~~~~

**[115]** `src/cpu/driver/runtime.cpp`

~~~~text
Structural copy of LAMMPS Verlet::run (src/verlet.cpp) communication
block on ctx.md.comm: nflag = neighbor->decide(); if 0: forward_comm;
else exchange + borders + neighbor->build; reverse_comm if newton.
Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[116]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS src/verlet.cpp::setup, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[117]** `src/cpu/driver/runtime.cpp`

~~~~text
LAMMPS src/output.cpp Output::setup, e8c4c278a8. Copyright (2003)
Sandia Corporation. GPL-2.0-only. Called by Run::command at the start
of every run — after Verlet::setup on a fresh one, alone (`run N pre
no`) on a continued one — and by Min::setup, to write dumps and thermo
for the current `update->ntimestep`. Each component applies its own
cadence and the `last_dump` never-twice rule.
~~~~

**[118]** `src/cpu/driver/runtime.cpp`, `src/cuda/driver/driver.cu`

~~~~text
LAMMPS src/min.cpp Min::run, e8c4c278a8. Copyright (2003) Sandia
Corporation. GPL-2.0-only. A minimization that stops before MAXITER
sets next_dump / next_thermo to the current timestep and calls
output->write: the final state is written once (never twice).
~~~~

**[119]** `src/cpu/driver/runtime.cpp`

~~~~text
Structural port of LAMMPS src/respa.cpp (Respa::setup, Respa::run,
Respa::recurse, copy_flevel_f, copy_f_flevel, sum_flevel_f),
e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
Corporation. GPL-2.0-only. LAMMPS keeps each style's energy and virial in
the style; Atomiverse force components accumulate into the Frame, so a
level stores its energy terms and virial next to its forces.
~~~~

**[120]** `src/cpu/dynamics/atom_sort.cpp`

~~~~text
@file cpu/dynamics/atom_sort.cpp
@brief Spatial reordering of owned atoms (LAMMPS atom_modify sort).
Triclinic Cartesian bounding bins follow src/atom.cpp Atom::setup_sort_bins,
LAMMPS a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Copyright (2003) Sandia Corporation. Under Contract DE-AC04-94AL85000,
the U.S. Government retains certain rights. GPL-2.0-only.
~~~~

**[121]** `src/cpu/dynamics/berendsen.cpp`

~~~~text
The bracket is unbounded below when T ≫ T₀ over a long coupling step, so
λ² can go negative and the scaling would be imaginary. LAMMPS
`fix_temp_berendsen.cpp` clamps λ to [0.8, 1.25] per step; the same
clamp is applied here so a cold start or a bad initial geometry damps
instead of exploding.
~~~~

**[122]** `src/cpu/dynamics/deform.cpp`

~~~~text
ERATE / TRATE formulas and the `L0`-at-fix-issue snapshot are mirrored
from `lammps/src/fix_deform.cpp`:
  * `FixDeform::init()` captures `set[i].lo_start`/`hi_start` from
    `domain->boxlo/boxhi` at fix-issue time (NOT the simulation-initial
    box) and sets `lo_stop`/`hi_stop` for ERATE / TRATE.
  * `FixDeform::apply_strain()` sets the per-step `lo_target`/`hi_target`.
    For ERATE it linearly interpolates start->stop, which reduces to
    `L = L0*(1 + R*t_elapsed)`. For TRATE it sets the target directly
    as `L = L0*exp(R*t_elapsed)`.
~~~~

**[123]** `src/cpu/dynamics/fix_aveforce.cpp`

~~~~text
LAMMPS stable_22Jul2025 src/fix_aveforce.cpp: post_force and compute_vector.
~~~~

**[124]** `src/cpu/dynamics/fix_csvr.cpp`

~~~~text
@file cpu/dynamics/fix_csvr.cpp
@brief CPU CSVR (Bussi) thermostat implementation (LAMMPS
       `fix temp/csvr`, port reference e8c4c278a8; Sandia notice in the
       header).
~~~~

**[125]** `src/cpu/dynamics/fix_efield.cpp`

~~~~text
@file src/cpu/dynamics/fix_efield.cpp
@brief Constant-field path of LAMMPS `src/fix_efield.cpp`
       (`FixEfield::post_force`, charge term), checkout SHA e8c4c278a8.
       LAMMPS: Copyright (2003) Sandia Corporation, GNU GPL.
~~~~

**[126]** `src/cpu/dynamics/fix_force_projection.cpp`

~~~~text
LAMMPS stable_22Jul2025: fix_lineforce.cpp and fix_planeforce.cpp, post_force.
~~~~

**[127]** `src/cpu/dynamics/fix_smd_cvel.cpp`

~~~~text
@file cpu/dynamics/fix_smd_cvel.cpp
@brief LAMMPS 22 Jul 2025 EXTRA-FIX/fix_smd.cpp, FixSMD::smd_tether.
~~~~

**[128]** `src/cpu/dynamics/fix_viscous.cpp`

~~~~text
LAMMPS stable_22Jul2025, src/fix_viscous.cpp, FixViscous::post_force.
~~~~

**[129]** `src/cpu/dynamics/init.cpp`

~~~~text
Mirrors LAMMPS `Velocity::create()` (velocity.cpp:160):
  1. draw v from `dist` (uniform / gaussian), scale by 1/sqrt(m);
  2. remove COM velocity (`zero_momentum()`, velocity.cpp:738);
  3. rescale so the measured temperature equals the requested T
     (`rescale(t, t_desired)`, velocity.cpp:368).
~~~~

**[130]** `src/cpu/dynamics/init.cpp`

~~~~text
── 1. draw velocities from the chosen distribution ──────────────
LAMMPS scales the raw draw by `1/sqrt(m)` (velocity.cpp:287-291);
the absolute scale is then fixed by the temperature rescale in
step 3, so the per-component prefactor only needs to be consistent.
Keyed by tag (ATV::md::velocity_create_draws), the CUDA draw.
~~~~

**[131]** `src/cpu/dynamics/nose_hoover.cpp`

~~~~text
@see LAMMPS `FixNH::compute_temp_target()` (`src/fix_nh.cpp:2204`):
~~~~

**[132]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@file cpu/dynamics/nose_hoover_nh.cpp
@brief LAMMPS FixNH with a barostat: fix npt (thermostat on) or fix nph.
Initial kinetic-energy setup follows LAMMPS src/fix_nh.cpp,
e8c4c278a8599165a0321ebfcb4e4046ef79ad79 (setup, initial_integrate, remap).
Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[133]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
`T_stop` defaults to the -1 sentinel meaning "no ramp" — fold it
to `T_target` so `compute_temp_target` sees `T_start == T_stop`
and the linear interpolation degenerates to the constant
setpoint. This mirrors LAMMPS `fix_nh.cpp` ctor line
`t_target = t_start` when only one temperature is given.
~~~~

**[134]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
`pdim` = number of barostatted axes (LAMMPS `fix_nh.cpp`
`pdim = p_flag[0] + p_flag[1] + p_flag[2]`).
~~~~

**[135]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::setup()` (`src/fix_nh.cpp`) — the barostat /
     thermostat mass initialisation (`eta_mass`, `omega_mass`,
     `etap_mass`).
~~~~

**[136]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
LAMMPS-style empirical drag on *every* chain link of the backward
sweep. Matches `FixNH::nhc_temp_integrate` (`src/fix_nh.cpp`):
~~~~

**[137]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::compute_temp_target()` (`src/fix_nh.cpp`):
~~~~

**[138]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::nhc_temp_integrate()` (`src/fix_nh.cpp`).
~~~~

**[139]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::nhc_press_integrate()` (`src/fix_nh.cpp`). The
     innermost-link force `(W·ε̇² - kT)/Q_b[0]` matches LAMMPS's
     `(kecurrent - lkt_press)/etap_mass[0]` with `lkt_press = kt`
     for `pstyle == ISO`.
~~~~

**[140]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::nh_omega_dot()` + `FixNH::couple()` (`src/fix_nh.cpp`).
     Atomiverse integrates a per-axis `ε̇_α` for each barostatted
     axis, mirroring LAMMPS's per-axis `omega_dot[i]` loop guarded by
     `p_flag[i]`, and applies LAMMPS's `couple()` pressure-averaging
     rule.

**Pressure coupling (mirrors `FixNH::couple()`).** When all three
axes are barostatted (`pdim_ == 3` — LAMMPS `pstyle == ISO` /
`pcouple == XYZ`), `couple()` sets every `p_current[i]` to the
*averaged* pressure `trace(σ)/(3V)`; the three `omega_dot` are then
driven by the identical force and stay equal — a single isotropic
volume DOF. When only some axes are active, each uses its own
diagonal stress `σ_αα/V`. Honouring this averaging is what makes the
all-axes case reduce **bit-for-bit** to the legacy isotropic scalar
`G_ε` (msu-pe-align-01 ac-004 regression guard) — driving the three
axes from the slightly-unequal instantaneous per-axis stress would
be a different (still valid) trajectory.
~~~~

**[141]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
Standard MTK sign convention (Tuckerman 2006, LAMMPS `fix_nh.cpp`):
pressure positive ⇔ compressive. `frame.meta.get(kStress)[0..2]` holds the
per-axis pair-virial diagonal; the kinetic diagonal `2·KE_α` is
computed fresh from the current velocities (NOT
`frame.meta.get(kStressKinetic)`, which holds the previous step's
end-of-step velocities, before `kick_v_by_force` / `scale_v_by_baro`
— a stale kinetic part pumped a runaway box drift; see
tests/cpu/md/test_lammps_npt_parity.cpp).
~~~~

**[142]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::nh_v_press()` (`src/fix_nh.cpp`). LAMMPS scales
     velocity component α by `exp(-dt/2·(ω̇_α + mtk_term2))` (two
     `dt/4` applications); `mtk_term2 = Σ_active ω̇/(pdim·N)`.
~~~~

**[143]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
LAMMPS-exact: `mtk_term2 = Σ_{α active} ω̇ / (pdim·N)`
(`fix_nh.cpp:2564-2569`). For `pdim=3` with `Σ_active ε̇ = 3·ε̇` this
reduces to `ε̇/N`, and combined with `n_dof ≈ 3N` the per-axis
factor matches the legacy `exp(-(1+3/N_dof)·ε̇·dt/2)` at
equipartition. For `pdim<3` it follows LAMMPS exactly, restoring
anisotropic-NPT alignment under partial coupling.
~~~~

**[144]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
MTK velocity-coupling term — LAMMPS-exact (`fix_nh.cpp:2564-2569`):
  mtk_term2 = Σ_{α active} ω̇ / (pdim·N).
~~~~

**[145]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::nve_v()` (`src/fix_nh.cpp`) — the half-step
     velocity kick `v += dtf·f/m` with `dtf = 0.5·dt·ftm2v`; with a
     `drift` step, `FixNH::nve_x()` in the same sweep.
~~~~

**[146]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@brief MTK extended (conserved) Hamiltonian — the quantity an exact
       symplectic NPT integrator holds constant. Atom KE + PE +
       barostat KE + both NHC chains' KE/PE + p·V.
@see LAMMPS `FixNH::compute_scalar()` (`src/fix_nh.cpp`), which LAMMPS adds
     to PE+KE for its `econserve` thermo keyword; equal except for the
     barostat chain under `iso`.
~~~~

**[147]** `src/cpu/dynamics/nose_hoover_nh.cpp`

~~~~text
@see LAMMPS `FixNH::initial_integrate()` (front-half P1-P6) and
     `FixNH::final_integrate()` (back-half P7-P11), `src/fix_nh.cpp`.
     Atomiverse splits LAMMPS's `final_integrate()` across the MD
     `final_integrate` phase (P7) and `end_of_step` (P8-P11) so the
     `Reduce` MPI all-reduce can run in between.
~~~~

**[148]** `src/cpu/dynamics/nve_limit.cpp`

~~~~text
@file cpu/dynamics/nve_limit.cpp
@brief CPU velocity-Verlet with a per-step displacement (distance)
       cap. LAMMPS `fix nve/limit` (`lammps/src/fix_nve_limit.cpp`).

Audit verdict (spec lammps-api-align-02-nve): ALIGNED. The cap below
reproduces `fix_nve_limit.cpp` exactly — `vmax = xmax/dt` mirrors
`vlimitsq = (xlimit/dtv)^2` (L66), the Euclidean `vsq = v·v` test
matches L105/L168, the rescale `s = vmax/sqrt(vsq)` is algebraically
identical to LAMMPS `scale = sqrt(vlimitsq/vsq)`, and the cap is
applied in BOTH the `initial_integrate` and `final_integrate`
branches (matching `FixNVELimit::initial_integrate`/`final_integrate`).
~~~~

**[149]** `src/cpu/dynamics/nvt_sllod.cpp`, `src/cuda/dynamics/nvt_sllod.cu`

~~~~text
Step structure ported from LAMMPS `src/fix_nh.cpp` (FixNH
initial/final_integrate, nhc_temp_integrate, nh_v_temp),
`src/fix_nvt_sllod.cpp` and `src/fix_deform.cpp` (end_of_step,
pre_exchange flip), SHA e8c4c278a8599165a0321ebfcb4e4046ef79ad79.
Shear: stable_22Jul2025 FixNVTSllod::nh_v_temp, FixNH::nve_x and
Domain::remap_all, SHA c7ae612a9497437412cb787b78769570f48653dd.
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. GPL-2.0-only.
~~~~

**[150]** `src/cpu/dynamics/parrinello_rahman_npt.cpp`

~~~~text
@file cpu/dynamics/parrinello_rahman_npt.cpp
@brief Full-cell MTK / Parrinello–Rahman NPT integrator.
Initial kinetic-energy setup follows LAMMPS src/fix_nh.cpp,
a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[151]** `src/cpu/frame/box.cpp`

~~~~text
LAMMPS src/domain.cpp Domain::bbox, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
Copyright (2003) Sandia Corporation. Under Contract DE-AC04-94AL85000,
the U.S. Government retains certain rights. GPL-2.0-only.
Each Cartesian coordinate is linear, so choosing each endpoint by its
coefficient sign gives the same extrema as enumerating all eight corners.
~~~~

**[152]** `src/cpu/longrange/grid_remap.cpp`

~~~~text
Ported from LAMMPS `src/KSPACE/remap.cpp` and `src/pack.h`, checkout
e8c4c278a8. LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[153]** `src/cpu/longrange/lj_pme.cpp`

~~~~text
Dispersion PPPM after LAMMPS src/KSPACE/pppm_disp.cpp (make_rho,
poisson_ik, fieldforce, calc_csum) and pair_lj_long_coul_long.cpp,
c7ae612a9497437412cb787b78769570f48653dd.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[154]** `src/cpu/longrange/pencil_fft.cpp`

~~~~text
Ported from LAMMPS `src/KSPACE/fft3d.cpp`, checkout e8c4c278a8.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[155]** `src/cpu/longrange/pppm.cpp`

~~~~text
The mesh ghost exchange is a structural port of LAMMPS `src/grid3d.cpp`
(`Grid3d::setup_comm` ghost-box overlap with periodic images), checkout
`78a7ddf`: plans built once per mesh shape / decomposition, replayed each
step as value-only Irecv/Isend/Waitall between overlapping ranks — no
per-step collectives. The brick↔pencil remap and the distributed
transform live in `grid_remap.cpp` / `pencil_fft.cpp` (LAMMPS
`remap.cpp` / `fft3d.cpp`, checkout e8c4c278a8).

Charge assignment and the brick extents it needs are ports of LAMMPS
`src/KSPACE/pppm.cpp` (`set_grid_local`, `particle_map`, `make_rho`,
`fieldforce_ik`, `init`'s `set_distance(0.5*neighbor->skin + qdist)`) and
`src/grid3d.cpp` (`partition_grid`, `ghost_grid`, with
`MathExtra::tribbox` for the triclinic distance), checkout e8c4c278a8: the
centred order-p stencil nx + nlower … nx + nupper and the owned/ghost cell
ranges LAMMPS derives from it. The r2c/c2r ik field and the half-spectrum
energy/virial fold each stored mode with its conjugate partner
(`core/pppm_ik.h` `pppm_half_mode`) to equal LAMMPS `poisson_ik`'s full
complex transform and real part.
Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[156]** `src/cpu/longrange/pppm.cpp`

~~~~text
Mesh ghosts move on point-to-point plans (LAMMPS Grid3d port) and
the transform is the pencil FFT (LAMMPS fft_3d port). Both follow
the mesh, the bricks, the rank count and the FFT group.
~~~~

**[157]** `src/cpu/minimize/opt_log.cpp`

~~~~text
LAMMPS src/min.cpp Min::setup / Min::run and src/output.cpp
Output::setup / Output::write (thermo every iteration), e8c4c278a8.
Copyright (2003) Sandia Corporation. GPL-2.0-only. Row 0 is the initial
state; iteration s ends at completed iteration s + 1; an early stop
writes the final iteration unless already written (`last_thermo`).
~~~~

**[158]** `src/cpu/minimize/trajectory_writer.cpp`

~~~~text
LAMMPS src/min.cpp Min::setup / Min::run, src/min_cg.cpp MinCG::iterate
and src/output.cpp Output::setup / Output::write, e8c4c278a8. Copyright
(2003) Sandia Corporation. GPL-2.0-only. Setup dumps the initial state as
step 0; iteration s ends at `ntimestep = ++update->ntimestep` (completed
iteration s + 1) and dumps when that is a multiple of `every`; a stop
before MAXITER dumps the final state; `last_dump` writes no step twice.
~~~~

**[159]** `src/cpu/neighbor/cell_list.cpp`

~~~~text
Global-bin / local-window indexing adapted from LAMMPS src/nbin.cpp
NBin::coord2bin and src/nbin_standard.cpp. Thread-owned neighbor rows
follow src/OPENMP/npair_bin_omp.cpp and src/OPENMP/npair_omp.h;
flat stencil offsets, triclinic full stencils and tag ownership follow src/nstencil_bin.cpp and
src/npair_bin.cpp; full-to-half assembly follows src/npair_halffull.cpp
(e8c4c278a8).
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. Distributed under the GNU General
Public License; this adaptation is GPL-2.0-only.
~~~~

**[160]** `src/cpu/potentials/angle_cosine.cpp`

~~~~text
Port of LAMMPS `src/MOLECULE/angle_cosine.cpp` (`AngleCosine::compute`),
checkout SHA e8c4c278a8. LAMMPS: Copyright (2003) Sandia Corporation,
GNU General Public License. Tuple resolution and the threaded force
scratch follow `cpu::AngleHarmonic`.
~~~~

**[161]** `src/cpu/potentials/angle_cosine_squared.cpp`

~~~~text
@file cpu/potentials/angle_cosine_squared.cpp
@brief LAMMPS cosine/squared angle potential.
Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
Copyright (2003) Sandia Corporation. GNU General Public License.
~~~~

**[162]** `src/cpu/potentials/class2/angle_class2.cpp`

~~~~text
@brief Port of LAMMPS src/CLASS2/angle_class2.cpp (e8c4c278a8), AngleClass2::compute.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[163]** `src/cpu/potentials/class2/bond_class2.cpp`

~~~~text
@brief Port of LAMMPS src/CLASS2/bond_class2.cpp (e8c4c278a8), BondClass2::compute.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[164]** `src/cpu/potentials/class2/dihedral_class2.cpp`

~~~~text
@brief Port of LAMMPS src/CLASS2/dihedral_class2.cpp (e8c4c278a8), DihedralClass2::compute.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[165]** `src/cpu/potentials/class2/improper_class2.cpp`

~~~~text
@brief Port of LAMMPS src/CLASS2/improper_class2.cpp (e8c4c278a8),
ImproperClass2::compute and ImproperClass2::angleangle.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[166]** `src/cpu/potentials/class2/pair_lj_class2_coul_long.cpp`

~~~~text
@brief Port of compute in LAMMPS src/CLASS2/pair_lj_class2_coul_long.cpp
at e8c4c278a8; init_one is `potentials/class2/lj_class2_table.cpp`.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.
~~~~

**[167]** `src/cpu/potentials/dihedral_fourier.cpp`

~~~~text
Functional form of LAMMPS `src/EXTRA-MOLECULE/dihedral_fourier.cpp`; the
loop is the shared `md::PeriodicTorsionSet`.
~~~~

**[168]** `src/cpu/potentials/dihedral_table.cpp`

~~~~text
Periodic table convention from LAMMPS stable_22Jul2025_update4
src/MOLECULE/dihedral_table.cpp (spline_table, compute_table) and .h (uf_lookup).
~~~~

**[169]** `src/cpu/potentials/eam.cpp`

~~~~text
Density/embedding communication algorithm ported from LAMMPS
`src/MANYBODY/pair_eam.cpp` and `src/OPENMP/pair_eam_omp.cpp`, checkout `a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. Distributed under the GNU General
Public License (GPL-2.0-only).
~~~~

**[170]** `src/cpu/potentials/improper_cvff.cpp`

~~~~text
Functional form of LAMMPS `src/MOLECULE/improper_cvff.cpp` (n = 0 … 6,
d = ±1); the loop is the shared `md::PeriodicTorsionSet` with δ = 0 / π.
~~~~

**[171]** `src/cpu/potentials/internal/screened_lj_compute.h`

~~~~text
@brief CPU half-list compute shared by the 12-6 and 9-6 Ewald pair styles.
Special Coulomb compensation and LJ tally ported from LAMMPS
src/KSPACE/pair_lj_cut_coul_long.cpp and src/CLASS2/pair_lj_class2_coul_long.cpp at e8c4c278a8.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.
~~~~

**[172]** `src/cpu/potentials/pair_lj_cut.cpp`

~~~~text
The tail correction follows LAMMPS `PairLJCut::init_one`
(`src/pair_lj_cut.cpp`, etail_ij / ptail_ij via `core/lj_type_table.h`),
`src/compute_pe.cpp` (etail/V) and `ComputePressure::virial_compute`
(`src/compute_pressure.cpp`, ptail/V on the diagonal). LAMMPS checkout
`e8c4c278a8`:

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  LAMMPS development team: developers@lammps.org

  Copyright (2003) Sandia Corporation.  Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software.  This software is distributed under
  the GNU General Public License.
~~~~

**[173]** `src/cpu/potentials/sw.cpp`

~~~~text
LAMMPS full-list Newton ownership. XOR gives the parity of
itag+jtag without overflowing a signed TagInt. Equal tags
use the unwrapped image coordinates, as in pair_sw_omp.cpp.
~~~~

**[174]** `src/cpu/potentials/tersoff.cpp`

~~~~text
@file cpu/potentials/tersoff.cpp
@brief Full-list traversal and Newton accumulation ported from LAMMPS
src/OPENMP/pair_tersoff_omp.cpp (e8c4c278a8, Axel Kohlmeyer) and
src/MANYBODY/pair_tersoff.cpp (stable_22Jul2025).
Copyright (2003) Sandia Corporation. Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software. Distributed under the GNU General
Public License (GPL-2.0-only).
~~~~

**[175]** `src/cpu/record/density_cube_writer.cpp`, `src/cpu/record/orbital_cube_writer.cpp`

~~~~text
LAMMPS src/min.cpp Min::setup / Min::run and src/output.cpp
Output::setup / Output::write, e8c4c278a8. Copyright (2003) Sandia
Corporation. GPL-2.0-only. Step = completed iterations: setup writes the
initial state (step 0), iteration s writes step s + 1 when on stride, an
early stop writes the final state, and no step is written twice
(`last_dump`) — so the file left behind is the final state's.
~~~~

**[176]** `src/cpu/record/mrec_recorder.cpp`, `src/cpu/record/xyz_recorder.cpp`

~~~~text
LAMMPS src/output.cpp Output::setup / Output::write and src/verlet.cpp
Verlet::run, e8c4c278a8. Copyright (2003) Sandia Corporation.
GPL-2.0-only. `update->ntimestep` is incremented at the top of every step,
so an end-of-step dump at timestep N holds the state after N steps; setup
writes the current timestep when it is a multiple of `every`, and
`last_dump` keeps a timestep from being written twice across runs.
~~~~

**[177]** `src/cpu/record/thermo.cpp`

~~~~text
LAMMPS src/output.cpp Output::setup / Output::write, src/verlet.cpp
Verlet::run and src/min.cpp Min::run, e8c4c278a8. Copyright (2003) Sandia
Corporation. GPL-2.0-only. `update->ntimestep` is incremented at the top
of every step, so the end-of-step line at timestep N reports the state
after N steps. Setup prints the header and the current timestep at the
start of every run (`thermo->header(); thermo->compute(0)`); the loop
prints when the timestep is a multiple of `thermo_every` and on the run's
last step (`next_thermo = MIN(next_thermo, update->laststep)`; with
`thermo_every == 0` only the last step); a minimization stopped early
prints its final step; `last_thermo` keeps a step from printing twice
within a run.
~~~~

**[178]** `src/cuda/asynchronous/capture_buffer.cu`

~~~~text
LAMMPS src/output.cpp Output::setup, e8c4c278a8. Copyright (2003)
Sandia Corporation. GPL-2.0-only.
~~~~

**[179]** `src/cuda/asynchronous/capture_buffer.cu`

~~~~text
LAMMPS src/min.cpp Min::run, e8c4c278a8: the final state of a
minimization stopped early, unless already written.
Bounded submission drains the ledger before this call, so the
worker's last valid delivery is visible even after invalid tickets.
~~~~

**[180]** `src/cuda/driver/driver.cu`

~~~~text
Per-type attribution for group thermostats (LAMMPS
`FixShake::dof(igroup)`); needs the `type` column to key on.
~~~~

**[181]** `src/cuda/driver/driver.cu`

~~~~text
LAMMPS src/output.cpp Output::setup, e8c4c278a8. Copyright (2003)
Sandia Corporation. GPL-2.0-only. Called by Run::command at the start
of every run — after Verlet::setup on a fresh one, alone (`run N pre
no`) on a continued one — and by Min::setup, to write dumps and thermo
for the current `update->ntimestep`. Each component applies its own
cadence and the `last_dump` never-twice rule; the launches are eager
(outside every step graph) and enqueue device work only.
~~~~

**[182]** `src/cuda/driver/driver.cu`

~~~~text
Structural port of LAMMPS src/respa.cpp (Respa::setup, Respa::run,
Respa::recurse, copy_flevel_f, copy_f_flevel, sum_flevel_f),
e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
Corporation. GPL-2.0-only. The step's events come from
`ATV::md::Respa::step_events`, the op levels from `respa_op_levels`, as on
the CPU. Forces are fixed point, so the level sum is exact. A level
also stores its energy terms and virial: force kernels accumulate into the
Frame's scalars, which `force_clear` resets on every level. Single GPU:
rows never move and there are no ghost atoms to refresh.
~~~~

**[183]** `src/cuda/dynamics/deform.cu`

~~~~text
@file cuda/dynamics/deform.cu
@brief Deform -- uniaxial constant-strain-rate deformation, the device
       twin of `cpu::md::Deform` (LAMMPS `fix deform` erate / trate,
       `remap x`; `src/fix_deform.cpp` FixDeform::init / apply_strain).
~~~~

**[184]** `src/cuda/dynamics/fix_addforce.cu`

~~~~text
@file cuda/dynamics/fix_addforce.cu
@brief Constant path of LAMMPS stable_22Jul2025 src/fix_addforce.cpp,
FixAddForce::post_force, with orthorhombic Domain::unmap.
~~~~

**[185]** `src/cuda/dynamics/fix_csvr.cu`

~~~~text
@file cuda/dynamics/fix_csvr.cu
@brief CUDA CSVR (Bussi) thermostat (LAMMPS `fix temp/csvr`, port
       reference e8c4c278a8; Sandia notice in the header).
~~~~

**[186]** `src/cuda/dynamics/fix_efield.cu`

~~~~text
Port of the constant-field charge term of LAMMPS `src/fix_efield.cpp`
(`FixEfield::post_force`: `f += q E qe2f`, `fsum[0] -= F · unwrap`), checkout
SHA e8c4c278a8. LAMMPS: Copyright (2003) Sandia Corporation, GNU GPL.
~~~~

**[187]** `src/cuda/dynamics/nose_hoover_nh.cu`

~~~~text
@file cuda/dynamics/nose_hoover_nh.cu
@brief Device-resident FixNH: fix npt, or fix nph without the atom
       thermostat. Scalar NHC laws are shared with CPU.
Ported from LAMMPS src/KOKKOS/fix_nh_kokkos.cpp and src/fix_nh.cpp,
e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia Corporation.
Under Contract DE-AC04-94AL85000 the U.S. Government retains certain rights.
GPL-2.0-only.
~~~~

**[188]** `src/cuda/longrange/lj_pme.cu`

~~~~text
Dispersion PPPM after LAMMPS src/KSPACE/pppm_disp.cpp (poisson_ik,
fieldforce) and pair_lj_long_coul_long.cpp (compute),
c7ae612a9497437412cb787b78769570f48653dd.
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[189]** `src/cuda/longrange/pme.cu`

~~~~text
The PPPM setting (`ReciprocalKind::PppmIk`) spreads and gathers on
LAMMPS's centred stencil, `src/KSPACE/pppm.cpp` `particle_map` /
`make_rho` / `fieldforce_ik` at checkout e8c4c278a8 (Copyright (2003)
Sandia Corporation, GPL-2.0-only), through `core/pppm_ik.h`; smooth PME
keeps the one-sided Essmann stencil.
~~~~

**[190]** `src/cuda/longrange/pme_stencil.cuh`

~~~~text
Centered PPPM mapping after LAMMPS src/KSPACE/pppm.cpp (e8c4c278a8).
LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
~~~~

**[191]** `src/cuda/minimize/minimize.cu`

~~~~text
LAMMPS src/min.cpp Min::setup → Output::setup, e8c4c278a8
(Copyright (2003) Sandia Corporation, GPL-2.0-only): the
initial state is written as step 0; iteration s ends at
completed iteration s + 1 (`++update->ntimestep`). The
budget's last iteration is `update->laststep`: thermo prints
it whatever the cadence (`samples_final_step`).
~~~~

**[192]** `src/cuda/neighbor/fused_search.cu`

~~~~text
Box change follows LAMMPS Neighbor::check_distance (src/neighbor.cpp,
SHA e8c4c278a8599165a0321ebfcb4e4046ef79ad79; Copyright (2003) Sandia
Corporation, GPL-2.0-only): the half-skin trigger shrinks by the motion
of the cell corners since the reference build (`core/neighbor_check.h`),
and a cell change that alone consumes the skin rebuilds. A changing cell
therefore no longer rebuilds on every step.
---------------------------------------------------------------------------
The trigger is computed once per block in FP64 from the FP64 cells; the
motion test runs on the primary coordinates against a cell narrowed once
to the scratch type.
~~~~

**[193]** `src/cuda/potentials/angle_cosine.cu`

~~~~text
Port of LAMMPS `src/MOLECULE/angle_cosine.cpp` (`AngleCosine::compute`),
checkout SHA e8c4c278a8. LAMMPS: Copyright (2003) Sandia Corporation,
GNU General Public License. Launch shape, fixed-point force deposit and
the energy/virial block reduction follow `cuda::AngleHarmonic`.
~~~~

**[194]** `src/cuda/potentials/class2/angle_class2.cu`

~~~~text
@file cuda/potentials/class2/angle_class2.cu
@brief Port of LAMMPS src/CLASS2/angle_class2.cpp (e8c4c278a8),
       AngleClass2::compute, through the shared tuple kernel.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[195]** `src/cuda/potentials/class2/bond_class2.cu`

~~~~text
@file cuda/potentials/class2/bond_class2.cu
@brief Port of LAMMPS src/CLASS2/bond_class2.cpp (e8c4c278a8),
       BondClass2::compute, through the shared tuple kernel.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[196]** `src/cuda/potentials/class2/dihedral_class2.cu`

~~~~text
@file cuda/potentials/class2/dihedral_class2.cu
@brief Port of LAMMPS src/CLASS2/dihedral_class2.cpp (e8c4c278a8),
       DihedralClass2::compute, through the shared tuple kernel.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[197]** `src/cuda/potentials/class2/improper_class2.cu`

~~~~text
@file cuda/potentials/class2/improper_class2.cu
@brief Port of LAMMPS src/CLASS2/improper_class2.cpp (e8c4c278a8),
       ImproperClass2::compute, through the shared tuple kernel.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
-------------------------------------------------------------------------
~~~~

**[198]** `src/cuda/potentials/class2/pair_lj_class2_coul_long.cu`

~~~~text
@file cuda/potentials/class2/pair_lj_class2_coul_long.cu
@brief Port of `PairLJClass2CoulLong::compute` (LAMMPS
       src/CLASS2/pair_lj_class2_coul_long.cpp at e8c4c278a8) onto the
       typed screened pair of `internal/screened_pair.cuh` with the 9-6
       repulsion of `potentials/class2/terms.h`; init_one is
       `potentials/class2/lj_class2_table.cpp`.
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.
~~~~

**[199]** `src/cuda/potentials/internal/harmonic_angle.cuh`

~~~~text
Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
(e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
Harmonic bend from LAMMPS src/MOLECULE/angle_harmonic.cpp (e8c4c278a8).
Squared cosine derivative from LAMMPS src/MOLECULE/angle_cosine_squared.cpp
(c7ae612a9497437412cb787b78769570f48653dd).
~~~~

**[200]** `src/cuda/potentials/internal/screened_pair.cuh`

~~~~text
A pair whose nearest bond-graph shell (1, 2, 3) has weights ≠ (1, 1)
(or any weights when the ordinary LJ interaction is switched)
leaves the tiles and is evaluated here, with minimum image, as LAMMPS
`PairLJCutCoulLong::compute` / `PairLJClass2CoulLong::compute` do with a
kspace partner (`src/KSPACE/pair_lj_cut_coul_long.cpp`,
`src/CLASS2/pair_lj_class2_coul_long.cpp`, checkout `e8c4c278a8`):
factor_lj · LJ inside the pair's LJ cutoff and, inside the Coulomb cutoff
only, qq (factor_coul − erf(αr))/r — the unscaled erfc part minus the
(1 − factor_coul) plain share the reciprocal sum added. A bonded pair
beyond every cutoff contributes nothing, as on the CPU, whose neighbor
list never offers it.
~~~~

**[201]** `src/cuda/potentials/pair_lj_cut.cu`

~~~~text
Fractional special-bond weights follow LAMMPS `PairLJCut::compute`
(`src/pair_lj_cut.cpp`: factor_lj · forcelj and factor_lj · (evdwl −
offset) inside cutsq[itype][jtype]); the tail correction follows
`PairLJCut::init_one` (etail_ij / ptail_ij, `core/lj_type_table.h`),
`src/compute_pe.cpp` (etail/V) and `ComputePressure::virial_compute`
(`src/compute_pressure.cpp`, ptail/V on the diagonal). LAMMPS checkout
`e8c4c278a8`:

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  LAMMPS development team: developers@lammps.org

  Copyright (2003) Sandia Corporation.  Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software.  This software is distributed under
  the GNU General Public License.
~~~~

**[202]** `src/cuda/potentials/pair_lj_cut_coul_long.cu`

~~~~text
@file cuda/potentials/pair_lj_cut_coul_long.cu
@brief lj/cut/coul/long on the cluster-tile engine, plus the sparse
       Ewald special-bond exception correction.
Algorithm reference: OpenMM nonbonded.cu, findInteractingBlocks.cu and
nonbondedExceptions.cc,
commit 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e. Uses the published ideas
of parameter fusion, warp data exchange and a separate exception pass;
implementation is ATV-native, with no copied OpenMM source.
Typed LJ follows LAMMPS `lj/cut/coul/long` `init_one` semantics through
the shared `core/lj_type_table.h` (provenance there); each typed pair reads
its record from a read-only device table (LAMMPS `lib/gpu` keeps per-type
lj1..lj4 / cutsq / offset the same way). The exception pass applies the
LAMMPS `PairLJCutCoulLong::compute` cutoffs (`src/KSPACE/
pair_lj_cut_coul_long.cpp`, checkout `e8c4c278a8`): LJ only for
r² < cut_ljsq(i, j), Coulomb including the −(1 − factor_coul) qq/r
correction only for r² < cut_coulsq. The LJ tail correction is the LAMMPS
`init_one` etail/ptail (`core/lj_type_table.h`) applied as in
`src/compute_pe.cpp` (etail/V) and `ComputePressure::virial_compute`
(`src/compute_pressure.cpp`, ptail/V on the diagonal):

  LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
  https://www.lammps.org/, Sandia National Laboratories
  LAMMPS development team: developers@lammps.org

  Copyright (2003) Sandia Corporation.  Under the terms of Contract
  DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
  certain rights in this software.  This software is distributed under
  the GNU General Public License.
~~~~

**[203]** `src/portable/potentials/pair_lj_cut.cpp` (was `src/kokkos/potentials/pair_lj_cut.cpp`)

~~~~text
@file kokkos/potentials/pair_lj_cut.cpp
@brief Serial execution-space port of LAMMPS `lj/cut/kk` pair kernel.
~~~~

**[204]** `src/potentials/class2/lj_class2_table.cpp`

~~~~text
@file potentials/class2/lj_class2_table.cpp
@brief Port of `PairLJClass2::init_one` mixing, prefactors and tail
       (LAMMPS src/CLASS2/pair_lj_class2.cpp and
       pair_lj_class2_coul_long.cpp at e8c4c278a8).
----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.
~~~~

## PySCF

The program's own `NOTICE` file is reproduced under "Licence texts".

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/core/gto.h` | cites | not stated | not stated | not stated | 205 |
| `include/atomiverse/core/stage.h` | cites | `pyscf/cc/ccsd.py`, `pyscf/cc/rccsd.py`, `pyscf/mcscf/mc1step.py` | not stated | not stated | 206, 207 |
| `include/atomiverse/core/unit_constants.h` | cites | `pyscf/data/nist.py` | not stated | not stated | 208 |
| `include/atomiverse/cpu/gpw/basis_data/dftd3_reference.h` | generated by | not stated | not stated | LGPL-3.0-or-later, Apache-2.0 | 209 |
| `include/atomiverse/cpu/linalg/internal/cdiis_product.h` | transplanted | `lib/np_helper/npdot.c`, `omp_reduce.c`, `lib/numpy_helper.py` | 2.15.1 | Apache-2.0, BSD-3-Clause | 210 |
| `include/atomiverse/cpu/linalg/internal/density_product.h` | transplanted | `pyscf/lib/np_helper/npdot.c`, `pyscf/lib/np_helper/omp_reduce.c` | 2.15.1 | Apache-2.0 | 211 |
| `include/atomiverse/cpu/linalg/internal/diis_mixer.h` | transplanted | `scf/diis.py`, `lib/diis.py` | 2.15.1 | Apache-2.0 | 212 |
| `include/atomiverse/cpu/scf/basis_data/aug_ccpvdz.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/ccpvdz.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/def2_jkfit.h` | cites | not stated | 2.15.1, v0.8.12 | Apache-2.0 | 214 |
| `include/atomiverse/cpu/scf/basis_data/def2_svp.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/def2_tzvp.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/def2_tzvppd.h` | cites | `gto/basis/def2-tzvppd.dat` | 2.15.1 | not stated | 215 |
| `include/atomiverse/cpu/scf/basis_data/ecp_def2.h` | emitted by | not stated | not stated | not stated | 216 |
| `include/atomiverse/cpu/scf/basis_data/pople_631g.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/pople_631gs.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/pople_631pgs.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/basis_data/sto3g.h` | emitted by | not stated | not stated | not stated | 213 |
| `include/atomiverse/cpu/scf/cisd.h` | cites | `ci/cisd.py` | not stated | not stated | 217 |
| `include/atomiverse/cpu/scf/complex_ghf.h` | cites | `pyscf/scf/ghf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 218 |
| `include/atomiverse/cpu/scf/dhf.h` | transplants | `pyscf/scf/dhf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 219, 220 |
| `include/atomiverse/cpu/scf/grid.h` | cites | `pyscf/grad/rks.py` | 2.15.1 | not stated | 221, 222 |
| `include/atomiverse/cpu/scf/internal/becke_grid.h` | transplanted | `dft/gen_grid.py`, `lib/dft/grid_basis.c`, `grad/rks.py` | 2.15.1 | Apache-2.0 | 223 |
| `include/atomiverse/cpu/scf/internal/casscf_cycle.h` | reference | `pyscf/mcscf/mc1step.py` | not stated | not stated | 224 |
| `include/atomiverse/cpu/scf/internal/ccsd_spatial.h` | cites | `pyscf/cc/rccsd.py`, `pyscf/cc/ccsd.py` | 2.14.0 | not stated | 225 |
| `include/atomiverse/cpu/scf/internal/complex_ghf.h` | transplants, follow | `pyscf/scf/ghf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 226, 227 |
| `include/atomiverse/cpu/scf/internal/core_derivatives.h` | cites | `grad/rhf.py` | 2.15.1 | Apache-2.0 | 228 |
| `include/atomiverse/cpu/scf/internal/dhf.h` | transplants | `pyscf/scf/dhf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 229 |
| `include/atomiverse/cpu/scf/internal/eri_derivatives.h` | cites | `grad/rhf.py`, `lib/vhf/nr_direct.c`, `lib/vhf/hessian_screen.c` | 2.15.1 | Apache-2.0 | 230 |
| `include/atomiverse/cpu/scf/internal/exact_jk.h` | cites | `lib/vhf/nr_direct.c` | 2.15.1 | Apache-2.0 | 231 |
| `include/atomiverse/cpu/scf/internal/kpoint_hf.h` | transplanted, follow | `pyscf/pbc/scf/khf.py`, `pyscf/pbc/scf/kuhf.py`, `pyscf/pbc/scf/hf.py`, `pyscf/pbc/df/fft.py`, `pyscf/pbc/df/fft_jk.py`, `pyscf/pbc/tools/pbc.py`, `pyscf/pbc/gto/cell.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 232, 233, 234 |
| `include/atomiverse/cpu/scf/internal/level_shift.h` | reference | `scf/hf.py`, `scf/uhf.py` | 2.15.1 | Apache-2.0 | 235 |
| `include/atomiverse/cpu/scf/internal/overlap_derivatives.h` | transplanted | `grad/rhf.py`, `grad/uhf.py` | 2.15.1 | Apache-2.0 | 236 |
| `include/atomiverse/cpu/scf/internal/sap_data.h` | transcribed | `pyscf/gto/basis/sap_grasp_large.dat`, `/gto/basis/sap_grasp_large.dat` | 2.14.0 | not stated | 237 |
| `include/atomiverse/cpu/scf/internal/sap_guess.h` | transcribed | `sap_grasp_large.dat` | not stated | not stated | 238 |
| `include/atomiverse/cpu/scf/internal/scf_moments.h` | transplanted | `scf/hf.py` | 2.15.1 | Apache-2.0 | 239 |
| `include/atomiverse/cpu/scf/internal/x2c.h` | transplant | not stated | not stated | not stated | 240 |
| `include/atomiverse/cpu/scf/internal/xc_density.h` | transplanted | `pyscf/dft/numint.py` | 2.15.1 | not stated | 241 |
| `include/atomiverse/cpu/scf/krhf.h` | cites | `pyscf/pbc/scf/khf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 242 |
| `include/atomiverse/cpu/scf/kuhf.h` | cites | `pyscf/pbc/scf/kuhf.py`, `pyscf/pbc/scf/khf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 243 |
| `include/atomiverse/cpu/scf/post_hf.h` | transplanted, mirrors | `pyscf.cc`, `pyscf/mcscf/__init__.py`, `pyscf/mcscf/mc1step.py`, `pyscf/cc/ccsd.py`, `pyscf/cc/rccsd.py` | 2.14.0 | not stated | 244, 245, 246, 247, 248, 249, 250 |
| `include/atomiverse/cpu/scf/response.h` | transplanted | not stated | not stated | not stated | 251 |
| `include/atomiverse/cpu/scf/solvent.h` | transplanted | not stated | not stated | not stated | 252 |
| `include/atomiverse/cpu/scf/stages/rohf_couple_stage.h` | cites | `pyscf/scf/rohf.py` | 2.14.0 | not stated | 253 |
| `include/atomiverse/cpu/scf/stages/rohf_occupation_stage.h` | cites | `scf/rohf.py` | not stated | not stated | 254 |
| `include/atomiverse/cpu/scf/xc_grid_engine.h` | reference | `numint.py` | not stated | not stated | 255 |
| `include/atomiverse/cpu/vibration/atomic_masses.h` | mirrors, copied verbatim | `pyscf/data/elements.py` | not stated | not stated | 256, 257 |
| `include/atomiverse/cpu/vibration/hessian_diagonalizer.h` | after | `pyscf/hessian/thermo.py` | not stated | not stated | 258 |
| `include/atomiverse/cpu/vibration/hessian_result.h` | faithful port | `pyscf/hessian/thermo.py` | not stated | not stated | 259 |
| `include/atomiverse/cpu/vibration/internal/rrho.h` | cites | `hessian/thermo.py` | not stated | not stated | 260 |
| `include/atomiverse/cpu/vibration/mass_weighting.h` | verbatim port | `pyscf/hessian/thermo.py` | not stated | not stated | 261 |
| `include/atomiverse/cpu/vibration/nist_constants.h` | mirrors | `pyscf/data/nist.py`, `nist.py` | 359744650e | not stated | 262, 263, 264, 265 |
| `include/atomiverse/cpu/vibration/normal_mode_writer.h` | cites | not stated | not stated | not stated | 266 |
| `include/atomiverse/cpu/vibration/thermochem.h` | faithful port | `pyscf/hessian/thermo.py` | not stated | not stated | 267 |
| `include/atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh` | transplanted | not stated | not stated | not stated | 268 |
| `include/atomiverse/cuda/scf/uhf.cuh` | cites | `scf/uhf.py`, `scf/hf.py`, `grad/uhf.py`, `scf/dhf.py`, `pbc/scf/khf.py`, `x2c/sfx2c1e_grad.py`, `df/df_jk.py`, `hessian/rhf.py` | not stated | not stated | 269 |
| `python/src/atomiverse/vibration.py` | faithful port | not stated | not stated | not stated | 270 |
| `src/cpu/linalg/density.cpp` | adapted from | `pyscf/scf/hf.py` | 2.15.1 | Apache-2.0 | 271 |
| `src/cpu/linalg/internal/diis_mixer.cpp` | transplanted | `scf/diis.py`, `lib/diis.py`, `lib/numpy_helper.py`, `lib/np_helper/{npdot.c`, `NPdgemm,omp_reduce.c` | 2.15.1 | Apache-2.0 | 272 |
| `src/cpu/observe/density.cpp` | cites | not stated | not stated | not stated | 273 |
| `src/cpu/scf/casscf.cpp` | transplanted | `pyscf/mcscf/__init__.py`, `pyscf/mcscf/mc1step.py` | 2.14.0 | not stated | 274 |
| `src/cpu/scf/ccsd_spatial.cpp` | cites | `pyscf/cc/rccsd.py`, `pyscf/cc/ccsd.py` | 2.14.0 | not stated | 275, 276, 277 |
| `src/cpu/scf/ccsd_triples.cpp` | cites | `cc/ccsd_t_slow.py` | not stated | not stated | 278 |
| `src/cpu/scf/complex_ghf.cpp` | cites | `pyscf/scf/ghf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 279 |
| `src/cpu/scf/dhf.cpp` | cites | `pyscf/scf/dhf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 280 |
| `src/cpu/scf/eom_ea_ccsd.cpp` | follow | `cc/rintermediates.py`, `cc/eom_rccsd.py` | not stated | not stated | 281 |
| `src/cpu/scf/eom_ip_ccsd.cpp` | cites | `cc/rintermediates.py` | not stated | not stated | 282 |
| `src/cpu/scf/grid.cpp` | transplanted, audited against, faithful port, as in, verbatim port | `dft/gen_grid.py`, `lib/dft/grid_basis.c`, `grad/rks.py`, `dft/radi.py`, `data/radii.py`, `pyscf/dft/gen_grid.py`, `pyscf/grad/rks.py` | 2.15.1 | Apache-2.0 | 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293 |
| `src/cpu/scf/internal/cart2sph.cpp` | cites | not stated | 2.14.0 | not stated | 294 |
| `src/cpu/scf/internal/complex_ghf.cpp` | transplanted | not stated | not stated | not stated | 295 |
| `src/cpu/scf/internal/core_derivatives.cpp` | transplanted/adapted | `pyscf/grad/rhf.py` | 2.15.1 | Apache-2.0 | 296 |
| `src/cpu/scf/internal/cvs_eom_ip.cpp` | follow | `cc/rintermediates.py`, `cc/eom_rccsd.py` | 2.15.1 | not stated | 297 |
| `src/cpu/scf/internal/dhf.cpp` | cites | `pyscf/scf/dhf.py`, `pyscf/scf/hf.py`, `pyscf/symm/sph.py` | 2.14.0 | not stated | 298 |
| `src/cpu/scf/internal/ecp_integrals.cpp` | transplanted | `lib/gto/nr_ecp.c`, `lib/gto/nr_ecp_deriv.c`, `grad/rhf.py` | 2.14.0, 2.15.1 | Apache-2.0 | 299, 300, 301, 302 |
| `src/cpu/scf/internal/exact_jk_direct.cpp` | transplanted | `lib/vhf/nr_direct.c`, `lib/vhf/nr_direct_dot.c`, `lib/vhf/optimizer.c` | 2.15.1 | Apache-2.0 | 303 |
| `src/cpu/scf/internal/gradient.cpp` | cites | `grad/rks.py`, `grad/uks.py`, `grad/rohf.py`, `grad/rhf.py`, `grad/uhf.py` | 2.15.1 | Apache-2.0 | 304, 305, 306 |
| `src/cpu/scf/internal/krhf_fermi.cpp` | cites | `pbc/scf/smearing.py`, `scf/smearing.py` | 2.15.1 | not stated | 307 |
| `src/cpu/scf/internal/level_shift.cpp` | cites | `scf/hf.py`, `scf/uhf.py` | 2.15.1 | Apache-2.0 | 308 |
| `src/cpu/scf/internal/nuclear_recurrence.h` | transplanted/adapted | `pyscf/grad/rhf.py` | 2.15.1 | Apache-2.0 | 309 |
| `src/cpu/scf/internal/one_electron.cpp` | as in | `lib/gto/fill_int2c.c`, `grad/rhf.py`, `grad/uhf.py` | 2.15.1 | Apache-2.0 | 310, 311, 312 |
| `src/cpu/scf/internal/scf_moments.cpp` | transplanted/adapted | `scf/hf.py` | 2.15.1 | Apache-2.0 | 313 |
| `src/cpu/scf/internal/selected_ci.cpp` | cites | `fci/selected_ci.py`, `lib/mcscf/select_ci.c` | 2.15.1 | not stated | 314 |
| `src/cpu/scf/internal/stability.cpp` | cites | `scf/stability.py`, `soscf/newton_ah.py` | not stated | not stated | 315 |
| `src/cpu/scf/internal/two_electron_gradient.cpp` | cites | `grad/rks.py` | not stated | not stated | 316 |
| `src/cpu/scf/internal/uccsd_cycle.cpp` | follow | `cc/uccsd.py` | not stated | not stated | 317 |
| `src/cpu/scf/krhf.cpp` | cites | `pyscf/pbc/scf/khf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 318 |
| `src/cpu/scf/kuhf.cpp` | cites | `pyscf/pbc/scf/kuhf.py`, `pyscf/pbc/scf/khf.py`, `pyscf/scf/hf.py` | 2.14.0 | not stated | 319 |
| `src/cpu/scf/minao_data.cpp` | generated by | `ano.dat` | 2.15.1 | not stated | 320 |
| `src/cpu/scf/npa.cpp` | cites | `data/elements.py` | 2.15.1 | Apache-2.0 | 321 |
| `src/cpu/scf/rys_eri.cpp` | transplanted | `grad/rhf.py`, `lib/vhf/nr_direct.c`, `lib/vhf/hessian_screen.c` | 2.15.1 | Apache-2.0 | 322 |
| `src/cpu/scf/slater_determinant.cpp` | transplanted | `pyscf/scf/hf.py`, `pyscf/scf/uhf.py` | 2.15.1 | Apache-2.0 | 323 |
| `src/cpu/scf/tdhf.cpp` | as in | `tdscf/rhf.py`, `tdscf/uhf.py` | not stated | not stated | 324, 325 |
| `src/cpu/vibration/hessian_diagonalizer.cpp` | cites | `pyscf/hessian/thermo.py` | not stated | not stated | 326 |
| `src/cuda/scf/ccsd.cu` | follow | `cc/rccsd.py`, `cc/rintermediates.py` | not stated | not stated | 327 |
| `src/cuda/scf/delta_scf.cu` | cites | `scf/addons.py` | not stated | not stated | 328 |
| `src/cuda/scf/device_integrals.cu` | cites | `pyscf/scf/hf.py` | not stated | not stated | 329 |
| `src/cuda/scf/kuhf.cu` | reference | `pbc/df/fft_jk.py`, `pbc/scf/kuhf.py` | not stated | not stated | 330 |
| `src/cuda/scf/selected_ci.cu` | cites | `lib/mcscf/select_ci.c` | 2.15.1 | not stated | 331 |
| `src/cuda/scf/tdhf.cu` | cites | `tdscf/uhf.py` | not stated | not stated | 332 |
| `src/cuda/scf/uccsd.cu` | as in | `cc/uccsd.py` | not stated | not stated | 333 |
| `src/cuda/vibration/hessian.cu` | cites | `hessian/thermo.py` | not stated | not stated | 334 |

**[205]** `include/atomiverse/core/gto.h`

~~~~text
@brief GTO normalization factor for Cartesian d shells (l=2).
@details Shared across all six Cartesian components (d_xx .. d_zz)
  using libcint / PySCF convention — the "off-diagonal" norm where
  <d_xy|d_xy> = 1 but <d_xx|d_xx> = 3 (extra factor (2*2-1)!! = 3).
  SCF handles the non-identity overlap naturally via the generalized
  eigenproblem, so the convention does not need to be "fixed" at
  integral time; it does need to MATCH libcint/PySCF bit-for-bit.
  N = (2*alpha/pi)^{3/4} * 4*alpha, i.e. the l_x=l_y=1 Cartesian
  primitive normalization.
@param alpha Gaussian exponent.
@return Normalization factor.
~~~~

**[206]** `include/atomiverse/core/stage.h`

~~~~text
`cpu::scf::CCSD` and `cpu::scf::CC2` are `cpu::Driver<cc::Phase>`. One
iteration is PySCF `pyscf/cc/ccsd.py` `kernel`: `update_amps` →
`run_diis` → `energy`, then the residual is published for a Criterion.
CC2's doubles residual is `pyscf/cc/rccsd.py` `update_amps` with
`cc.cc2`. `kind_of` returns `PhaseKind::SCF` (a self-consistency loop,
same discriminant as NDDO).
~~~~

**[207]** `include/atomiverse/core/stage.h`

~~~~text
`cpu::scf::CASSCF` is `cpu::Driver<mc::Phase>`. One iteration is the
macro cycle of PySCF `pyscf/mcscf/mc1step.py` `kernel`: apply the
pending orbital rotation (`rotate_mo`; identity on the first pass),
solve the active-space CI (`casci`), build the orbital gradient
(`gen_g_hop`'s antisymmetric generalized Fock), then publish max |g|
for a Criterion. `kind_of` returns `PhaseKind::SCF`.
~~~~

**[208]** `include/atomiverse/core/unit_constants.h`

~~~~text
CODATA 2006 round-trip values (BOHR = 0.52917721092 Å,
HARTREE2EV = 27.211386245988) are pinned to PySCF's
`pyscf/data/nist.py` so integrals match the ground-truth path
bit-for-bit.
~~~~

**[209]** `include/atomiverse/cpu/gpw/basis_data/dftd3_reference.h`

~~~~text
clang-format off
Generated by tools/pyscf_oracle/transplant_d3_tables.py. Do not edit.
simple-dftd3 v1.7.0 @ 84cb7cddd8d6669c4ecd59b06d53e0d373656239:
src/dftd3/reference.f90, data/r4r2.f90, data/vdwrad.f90; LGPL-3.0-or-later.
mctc-lib v0.7.0 src/mctc/data/covrad.f90; Apache-2.0.
reference.f90 SHA256 6551131d1d2c6fa186de0eb753f862b935bb60024dd74cf0eefb650eed9b126b
r4r2.f90 SHA256 c339eec5d337fed885fbb3bff521f9c972bedcf368a435e24e58c110f6dd1925
vdwrad.f90 SHA256 3f08b5755bfd643d6dbb56fd544c117145473a4b27138978a25d0475af985575
covrad.f90 SHA256 fdbd599664a7f113633d96110531d810fdc8e54b6db26d4f584120d9c7cec314
~~~~

**[210]** `include/atomiverse/cpu/linalg/internal/cdiis_product.h`

~~~~text
@file cpu/linalg/internal/cdiis_product.h
Output ownership transplanted from PySCF 2.15.1,
lib/np_helper/npdot.c:NPdgemm and omp_reduce.c:NPomp_split;
layout/strides from lib/numpy_helper.py:ddot/_dgemm.
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
Licensed under Apache-2.0, https://www.apache.org/licenses/LICENSE-2.0 .
Distributed WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
Output panels bound both dimensions and m*n*k, avoiding nested vendor
teams without changing process-wide OpenMP or BLAS settings. No k reduction.
The serial-call volume follows OpenBLAS 0.3.26 interface/gemm.c
(SMP_THRESHOLD_MIN * GEMM_MULTITHREAD_THRESHOLD), BSD-3-Clause.
~~~~

**[211]** `include/atomiverse/cpu/linalg/internal/density_product.h`

~~~~text
@file cpu/linalg/internal/density_product.h
Output-column ownership transplanted from PySCF 2.15.1,
pyscf/lib/np_helper/npdot.c:121-136 (NPdgemm) and
pyscf/lib/np_helper/omp_reduce.c:25-41 (NPomp_split).
Copyright 2014-2018 The PySCF Developers. Apache-2.0.
Each owner's columns are further blocked to keep individual BLAS calls
small. Outputs are disjoint; there are no private matrices or reductions.
~~~~

**[212]** `include/atomiverse/cpu/linalg/internal/diis_mixer.h`

~~~~text
@file cpu/linalg/internal/diis_mixer.h
@brief Gaussian coupled-spin CDIIS, with physical circular history slots.
Transplanted from PySCF 2.15.1, scf/diis.py (CDIIS/get_err_vec) and
lib/diis.py (DIIS.update/extrapolate), Apache-2.0.
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
Licensed under the Apache License, Version 2.0; see
https://www.apache.org/licenses/LICENSE-2.0 . Distributed WITHOUT WARRANTIES
OR CONDITIONS OF ANY KIND, express or implied.
~~~~

**[213]** `include/atomiverse/cpu/scf/basis_data/aug_ccpvdz.h`, `include/atomiverse/cpu/scf/basis_data/ccpvdz.h`, `include/atomiverse/cpu/scf/basis_data/def2_svp.h`, `include/atomiverse/cpu/scf/basis_data/def2_tzvp.h`, `include/atomiverse/cpu/scf/basis_data/pople_631g.h`, `include/atomiverse/cpu/scf/basis_data/pople_631gs.h`, `include/atomiverse/cpu/scf/basis_data/pople_631pgs.h`, `include/atomiverse/cpu/scf/basis_data/sto3g.h`

~~~~text
Emitted by `tools/gen_basis_data.py` from PySCF's `mol._basis`
dictionary, so numerical values match the PySCF ground-truth path
bit-for-bit. Contraction coefficients use the unnormalized
convention (physical GTO normalization is applied by
`ShellList` constructor).
~~~~

**[214]** `include/atomiverse/cpu/scf/basis_data/def2_jkfit.h`

~~~~text
Source: PySCF 2.15.1, gto/basis/def2-universal-jkfit.dat,
Apache-2.0 (PySCF LICENSE/NOTICE). Basis Set Exchange v0.8.12,
data version 1 from Turbomole 7.3.
Source SHA256: 8970edf068a6010954535eb2b1ee978900dbea989b20e305c730dabb0298de5a
Loaded with gto.basis.load(..., optimize=False); source shell
order, exponents and signed/nonunit coefficients are unchanged.
No normalization, shell merging or truncation occurs here.
~~~~

**[215]** `include/atomiverse/cpu/scf/basis_data/def2_tzvppd.h`

~~~~text
Source: PySCF 2.15.1 gto/basis/def2-tzvppd.dat via
gto.basis.load; Rappoport and Furche, JCP 133, 134105 (2010).
Shell order is PySCF's; all shells have one contraction.
g shells are retained even where the orbital engine rejects them.
Shared def2-ECP rows match gto.basis.load_ecp('def2-svp', Z).
~~~~

**[216]** `include/atomiverse/cpu/scf/basis_data/ecp_def2.h`

~~~~text
Emitted by `tools/gen_basis_data.py` from PySCF's
`gto.basis.load_ecp("def2-svp", El)` data, so numerical values
match the PySCF ground-truth path bit-for-bit. Channel storage
follows the PySCF/def2 convention: projector channels hold
U_l - U_L; the LAST channel of each AtomEcp is the local part U_L
(PySCF l = -1, relabeled to l = L = 1 + max projector l).
Exponents/coefficients in atomic units (Bohr^-2 / Hartree).
~~~~

**[217]** `include/atomiverse/cpu/scf/cisd.h`

~~~~text
Not a method of `RHF` or `MeanFieldMethod`. Call `mf.run` first. Parent
singles are the same TDA roots as `TDA<RHF>::run`. PySCF 2.14 has no
CIS(D) product (`ci/cisd.py` `CISD(mf)` solves ground-state CI).
@tparam Method Concrete mean-field type. Instantiated for `RHF`.
~~~~

**[218]** `include/atomiverse/cpu/scf/complex_ghf.h`

~~~~text
The SCF loop is `cpu::Driver<scf::Phase>` (`fock → mix → diagonalize →
density → check`), the same preset shape as `cpu::md::MD`. PySCF 2.14.0
`pyscf/scf/ghf.py` (`GHF.get_hcore`, `get_ovlp`, `get_jk`, `get_veff`,
`get_occ`, `x2c1e`) and `pyscf/scf/hf.py` (`kernel`, `energy_elec`,
`energy_tot`) are that loop. It is not a `MeanFieldMethod` (that class
stores real matrices).
~~~~

**[219]** `include/atomiverse/cpu/scf/dhf.h`

~~~~text
The SCF loop is `cpu::Driver<scf::Phase>` (`fock → mix → diagonalize →
density → check`), the same preset shape as `cpu::md::MD`. PySCF 2.14.0
`pyscf/scf/dhf.py` (`DHF`, `get_hcore`, `get_ovlp`, `get_jk_coulomb`,
`get_occ`, `energy_elec`, `kernel`) and `pyscf/scf/hf.py` (`kernel`,
`get_fock`, `eig`, `make_rdm1`, `energy_tot`) are that loop. It is not
a `MeanFieldMethod` (that class stores real matrices).
~~~~

**[220]** `include/atomiverse/cpu/scf/dhf.h`

~~~~text
Transplants `pyscf.scf.dhf.get_hcore`, `get_ovlp`, `get_occ`,
`energy_elec`, and the (LL|LL)+(SS|LL) Coulomb of `get_jk_coulomb`.
`run` writes `kEnergy` and `kEnergyElectronic` [eV]. `energy()` is
Hartree. Shells with l > 1 throw `dhf_ao_lgt1`. The (SS|SS) block
shifts H2 by about 1e-11 Ha and is not assembled. No Gaunt or Breit
term. No device path. The method does not assign convergence.
~~~~

**[221]** `include/atomiverse/cpu/scf/grid.h`

~~~~text
Selects the radial scheme, the angular Lebedev order set, and the
pruning policy for atom-centered DFT quadrature grids.
  - `SG0`:        legacy uniform-order grid (`n_radial`, `n_angular`
                  honoured verbatim, Treutler-Ahlrichs radial, no
                  per-shell angular pruning). Kept bit-for-bit
                  compatible with the pre-pruning default (50, 110).
  - `SG1`:        Gill-Johnson-Pople SG-1 standard grid
                  (Chem. Phys. Lett. 209, 506 (1993)) -- Euler-Maclaurin
                  radial (50 points), 5-region Lebedev pruning with
                  orders {6, 38, 86, 194, 86}, Becke size-adjusted
                  atomic radii. Design accuracy ~0.2 kcal/mol.
  - `MatchPySCF`: high-accuracy grid that reproduces PySCF's default
                  `level=3` -- Treutler-Ahlrichs M4 radial with
                  per-element (n_rad) counts and nwchem-style angular
                  pruning bounded by the level-3 maximum order
                  (302 for Z <= 10, 434 for Z > 10).
~~~~

**[222]** `include/atomiverse/cpu/scf/grid.h`

~~~~text
Based on PySCF 2.15.1's `grids_response_becke` / `gen_grid_partition`
(`pyscf/grad/rks.py`) and `get_smooth_function_derivative`, restricted to
the `original_becke` switching scheme (iterated `f(x) = (3x - x^3)/2`
applied three times). For one grid point `r_g` whose parent (owning) atom
is `parent`, it computes `dw_g/dR_A` -- the derivative of the *normalized*
Becke partition weight of `parent` with respect to every nuclear
coordinate `R_{A,d}`.
~~~~

**[223]** `include/atomiverse/cpu/scf/internal/becke_grid.h`

~~~~text
@file
@brief Private tiled Becke grid construction and moving-weight response.
Transplanted from PySCF 2.15.1 dft/gen_grid.py (gen_atomic_grids),
lib/dft/grid_basis.c (VXCgen_grid), and grad/rks.py (grids_response_becke).
Copyright 2014-2022 The PySCF Developers. Apache-2.0.
~~~~

**[224]** `include/atomiverse/cpu/scf/internal/casscf_cycle.h`

~~~~text
The product loop is `cpu::scf::CASSCF` (`Driver<mc::Phase>`). This type
is the engine that loop calls. The step order is PySCF
`pyscf/mcscf/mc1step.py` `kernel`: `rotate_mo`, then `casci`, then the
orbital gradient `gen_g_hop` packs from the generalized Fock. The
rotation generator is bounded inverse BFGS/SR1 for standalone CASSCF and BFGS
for the tightly stationary SC-NEVPT2 reference.
~~~~

**[225]** `include/atomiverse/cpu/scf/internal/ccsd_spatial.h`

~~~~text
The product loops are `cpu::scf::CCSD` and `cpu::scf::CC2`
(`Driver<cc::Phase>`). This type is the engine those loops call:
`update` is PySCF 2.14.0 `pyscf/cc/rccsd.py` `update_amps` (Hirata et
al., J. Chem. Phys. 120, 2581 (2004)). `cc2` selects that function's
`if cc.cc2` doubles residual (Christiansen, Koch & Jørgensen, Chem.
Phys. Lett. 243, 409 (1995)); the singles residual stays full CCSD.
`mix` is the accept step of `pyscf/cc/ccsd.py` `kernel` /
`CCSD.run_diis`, and `energy` is `rccsd.energy`. `RCCSD.kernel` calls
`CCSDBase.ccsd`, which runs this order. `pyscf/cc/ccsd.py`
`update_amps` raises on `cc2` and is not the residual. Nothing here
sets a converged flag.
~~~~

**[226]** `include/atomiverse/cpu/scf/internal/complex_ghf.h`

~~~~text
Transplants, contracted AO basis, `xuncontract=False`, `approx='1E'`:
  pyscf.scf.ghf.get_hcore / get_ovlp / get_jk / get_occ / get_veff
  pyscf.scf.hf.energy_elec / make_rdm1
  pyscf.x2c.x2c.SpinOrbitalX2CHelper.get_hcore
  pyscf.x2c.x2c._x2c1e_get_hcore / _sigma_dot / _block_diag
The modified-Dirac blocks inside `_x2c1e_get_hcore` are the
spin-orbital form of pyscf.scf.dhf.get_hcore (large–small kinetic
coupling, small-component `W/(4c²) − T`). Not transplanted:
pyscf.hessian.rhf.hess_elec (RHF CPHF; GHF.nuc_grad_method and
x2c.SCF.nuc_grad_method raise NotImplementedError) and
pyscf.df.df_jk.density_fit (JK selector; this path stores the dense ERI).
~~~~

**[227]** `include/atomiverse/cpu/scf/internal/complex_ghf.h`

~~~~text
Steps follow PySCF 2.14.0 `pyscf/scf/ghf.py` (`GHF.get_hcore`,
`get_ovlp`, `get_jk`, `get_veff`, `get_occ`, `x2c1e`) and
`pyscf/scf/hf.py` (`kernel`, `energy_elec`, `energy_tot`,
`make_rdm1`). `x2c` selects `GHF.x2c1e` or non-relativistic
`GHF.get_hcore`.
~~~~

**[228]** `include/atomiverse/cpu/scf/internal/core_derivatives.h`

~~~~text
Private molecular core response owner. All coordinates Bohr, energies Ha,
gradients Ha/Bohr. Algorithm: libcint v6.2.0 g1e.c/cint1e.c,
autocode/{intor1,grad1}.c; PySCF 2.15.1 grad/rhf.py (Apache-2.0).
Copyright (C) 2013- Qiming Sun; Copyright PySCF Developers.
~~~~

**[229]** `include/atomiverse/cpu/scf/internal/dhf.h`

~~~~text
Transplants PySCF 2.14.0 `pyscf/scf/dhf.py` (`DHF.get_hcore`,
`get_ovlp`, `get_occ`, `energy_elec`, `get_jk_coulomb` via
`_call_veff_llll` and `_call_veff_ssll`, `DHF.kernel`) and
`pyscf/scf/hf.py` (`kernel`, `get_fock`, `eig`, `make_rdm1`,
`energy_tot`) on l ≤ 1 shells. The j-adapted coefficients are
`pyscf.symm.sph.sph2spinor` for l = 0 and l = 1. The driver walks
the cycle; this type does not decide convergence.
~~~~

**[230]** `include/atomiverse/cpu/scf/internal/eri_derivatives.h`

~~~~text
Private complete five-leg shell response, before atom ownership/scatter.
Optimizer/direct batching: libcint v6.2.0 42ec76d6b57d8f0de8e515109c809f67e52040eb,
src/optimizer.c and src/cint2e.c, Apache-2.0, Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
Digest: PySCF 2.15.1 grad/rhf.py, lib/vhf/nr_direct.c, Apache-2.0,
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
Screening: PySCF 2.15.1 lib/vhf/hessian_screen.c, Apache-2.0,
Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
~~~~

**[231]** `include/atomiverse/cpu/scf/internal/exact_jk.h`

~~~~text
PySCF 2.15.1 lib/vhf/nr_direct.c JKArray, Apache-2.0. A worker
retains at most 16 output tiles per family, independent of molecular n².
~~~~

**[232]** `include/atomiverse/cpu/scf/internal/kpoint_hf.h`

~~~~text
Transplanted from PySCF 2.14.0 (read, not re-derived):
  - pyscf/pbc/scf/khf.py: `get_occ`, `make_rdm1`, `energy_elec`,
    `KSCF.get_veff` (vhf = J − ½K), `KRHF`
  - pyscf/pbc/scf/kuhf.py: `get_occ`, `make_rdm1`, `energy_elec`,
    `KUHF.get_veff` (J = Ja+Jb, vhf = J−K per spin), `KUHF.nelec`
  - pyscf/pbc/scf/hf.py: `energy_nuc` (= `cell.ewald`)
  - pyscf/pbc/df/fft.py: `get_nuc`
  - pyscf/pbc/df/fft_jk.py: `get_j_kpts`, `get_k_kpts`
  - pyscf/pbc/tools/pbc.py: `get_coulG` (exxdiv='ewald'), `madelung`,
    `fft` / `ifft` (NumPy normalization)
  - pyscf/pbc/gto/cell.py: `estimate_ke_cutoff`, `cutoff_to_mesh`,
    `ewald`, `make_kpts` (with_gamma, wrap_around off)
~~~~

**[233]** `include/atomiverse/cpu/scf/internal/kpoint_hf.h`

~~~~text
Steps follow PySCF 2.14.0 `pyscf/pbc/scf/khf.py` (`KRHF`,
`KSCF.get_fock`, `energy_elec`, `eig`, `make_rdm1`) and
`pyscf/scf/hf.py` `kernel`, with DIIS left off (`get_fock` `diis=None`).
~~~~

**[234]** `include/atomiverse/cpu/scf/internal/kpoint_hf.h`

~~~~text
Steps follow PySCF 2.14.0 `pyscf/pbc/scf/kuhf.py` (`KUHF.nelec`,
`get_veff` with `J = Ja+Jb` and `vhf = J−K`, `get_occ`, `energy_elec`,
`eig`), `pyscf/pbc/scf/khf.py` `KSCF.eig`, and `pyscf/scf/hf.py`
`kernel`, with DIIS left off (`get_fock` `diis=None`).
`n_alpha` and `n_beta` are mesh totals: `cell.spin = n_alpha - n_beta`
is not multiplied by the number of k-points.
~~~~

**[235]** `include/atomiverse/cpu/scf/internal/level_shift.h`

~~~~text
Reference: V. R. Saunders & I. H. Hillier, Int. J. Quantum Chem. 7, 699
(1973), DOI 10.1002/qua.560070407. As in PySCF, DIIS extrapolates
the unshifted Fock before the level shift and diagonalization. Atomiverse
damps the resulting density only while DIIS is inactive.
PySCF 2.15.1 scf/hf.py:805-825 and scf/uhf.py:get_fock, Apache-2.0.
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
~~~~

**[236]** `include/atomiverse/cpu/scf/internal/overlap_derivatives.h`

~~~~text
Private overlap response. Transplanted from libcint v6.2.0 src/g1e.c,
src/autocode/grad1.c, src/cint1e.c, src/optimizer.c, src/cart2sph.c
(Apache-2.0, Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>).
Frozen-W response: PySCF 2.15.1 grad/rhf.py and grad/uhf.py (Apache-2.0).
~~~~

**[237]** `include/atomiverse/cpu/scf/internal/sap_data.h`

~~~~text
@file cpu/scf/internal/sap_data.h
@brief Static SAP (superposition of atomic potentials) atomic-potential
       table: Lehtola's exchange-only LDA effective atomic radial
       potentials in the Gaussian-fitted error-function expansion form,
       Z = 1..118, transcribed once from PySCF 2.14.0
       `pyscf/gto/basis/sap_grasp_large.dat` (Basis Set Exchange entry
       "sap_grasp_large", data from S. Lehtola). GENERATED FILE -- edit
       tools/gen_sap_data.py, not this header. Regenerate with:

         python3 tools/gen_sap_data.py \
           <pyscf>/gto/basis/sap_grasp_large.dat \
           > include/atomiverse/cpu/scf/internal/sap_data.h
~~~~

**[238]** `include/atomiverse/cpu/scf/internal/sap_guess.h`

~~~~text
with V_A in the Gaussian-fitted error-function expansion form of
sap_data.h (S. Lehtola, L. Visscher, E. Engel, J. Chem. Phys. 152, 144105
(2020), DOI 10.1063/5.0004046, transcribed from PySCF's
sap_grasp_large.dat). One diagonalization of `F` (done by the caller)
yields the initial density — no density superposition step is needed.
~~~~

**[239]** `include/atomiverse/cpu/scf/internal/scf_moments.h`

~~~~text
@file cpu/scf/internal/scf_moments.h
@brief Private zero-origin molecular moments; atomic units internally.
Algorithm transplanted from libcint v6.2.0 src/g1e.c, src/g1e.h and
src/autocode/intor1.c (Apache-2.0, Copyright 2013 Qiming Sun), and PySCF
2.15.1 scf/hf.py dip_moment/quad_moment (Apache-2.0). No traceless transform.
~~~~

**[240]** `include/atomiverse/cpu/scf/internal/x2c.h`

~~~~text
Transplant of `pyscf.x2c.sfx2c1e_grad.gen_sf_hfw` /
`_gen_first_order_quantities` / `_get_r1` at `approx='1E'` in the
contracted AO basis (`hcore_grad_generator` with `xuncontract=False`,
so the contraction coefficient is absent). The two-electron integrals
and the overlap Pulay term are not part of this matrix — callers
replace only Tr[P · (dT+dV)] by Tr[P · dh^X2C]
(`pyscf.grad.rhf.grad_elec`).
~~~~

**[241]** `include/atomiverse/cpu/scf/internal/xc_density.h`

~~~~text
@file cpu/scf/internal/xc_density.h
@brief Real symmetric-density contraction transplanted from PySCF 2.15.1
pyscf/dft/numint.py: eval_rho (hermi=1, with_lapl=False),
_dot_ao_dm and _contract_rho. AO and P are column-major; no density clipping.
~~~~

**[242]** `include/atomiverse/cpu/scf/krhf.h`

~~~~text
The SCF loop is `cpu::Driver<scf::Phase>` (`fock → mix → diagonalize →
density → check`), the same preset shape as `cpu::md::MD`. PySCF 2.14.0
`pyscf/pbc/scf/khf.py` (`KRHF`, `KSCF.get_fock`, `energy_elec`, `eig`,
`make_rdm1`) and `pyscf/scf/hf.py` `kernel` are that loop with DIIS left
off (`get_fock` `diis=None`). It is not a `MeanFieldMethod` (that class
stays molecular / Γ).
~~~~

**[243]** `include/atomiverse/cpu/scf/kuhf.h`

~~~~text
The SCF loop is `cpu::Driver<scf::Phase>` (`fock → mix → diagonalize →
density → check`), the same preset shape as `cpu::md::MD` and
`cpu::scf::KRHF`. PySCF 2.14.0 `pyscf/pbc/scf/kuhf.py` (`KUHF.nelec`,
`get_veff` with `J = Ja+Jb` and `vhf = J−K`, `get_occ`, `energy_elec`,
`eig`), `pyscf/pbc/scf/khf.py` `KSCF.eig`, and `pyscf/scf/hf.py`
`kernel` are that loop with DIIS left off (`get_fock` `diis=None`).
It is not a `MeanFieldMethod` (that class stays molecular / Γ).
~~~~

**[244]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
Boundary transplanted from PySCF (not re-derived):
- `pyscf.mp.mp2.MP2(mf)` / `kernel` — correlation on a mean-field reference
- `pyscf.cc.ccsd.CCSD` / `ccsd_t` — CCSD and the (T) correction live on the
  CC object, not on the SCF class. CC2 is `pyscf.cc.rccsd.RCCSD` with
  `cc2=True` (`update_amps` / `energy` / `kernel`). Both amplitude
  iterations are `Driver<cc::Phase>`. `eomee_ccsd_singlet`, `ipccsd`,
  `eaccsd`, and `eomsf_ccsd` are methods of the CC object — not of
  `RHF` / `UHF`. EOM-CC2 is `CC2::eom_cc2`.
- `pyscf.mcscf.CASCI` / `CASSCF(mf, ncas, nelecas)` (`mc1step.kernel`)
  and `mrpt.NEVPT(mc)`. CASSCF's macro iteration is `Driver<mc::Phase>`.
~~~~

**[245]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
PySCF 2.14.0: `pyscf/mcscf/__init__.py` `CASSCF` and
`pyscf/mcscf/mc1step.py` `kernel` / `casci` / `gen_g_hop` / `rotate_mo`.
Orbital rotations use inverse BFGS with a local symmetric rank-one
update for resolved negative curvature.
~~~~

**[246]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
PySCF 2.14.0: `pyscf/cc/ccsd.py` `kernel` / `CCSD.run_diis` / `energy`,
and `pyscf/cc/rccsd.py` `update_amps` / `energy` (the spatial residual).
`ccsd_t` is `CCSD.ccsd_t`. EOM entries stay methods of this object.
~~~~

**[247]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Singlet EOM-EE-CCSD. Mirrors
       `pyscf.cc.ccsd.CCSD.eomee_ccsd_singlet` (which builds
       `eom_rccsd.EOMEESinglet(cc)`). Not a member of `RHF`.
@param frame Geometry [Å]. Drives a fresh SCF, then CCSD, then EOM.
@param n_states Number of lowest singlet roots (≥ 1).
@return Singlet ω [eV] plus CCSD energetics [Hartree].
@throws std::invalid_argument on a non-restricted reference, missing
        virtuals, a non-converged SCF or CCSD, or n_states out of range.
~~~~

**[248]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief EOM-SF-CCSD spin-flip excitations. Mirrors
       `pyscf.cc.uccsd.UCCSD.eomsf_ccsd`. Not a member of `UHF`.
@param frame Geometry [Å]. Drives a fresh UHF, then UCCSD, then SF-EOM.
@param n_states Number of lowest SF roots (≥ 1).
@param guess Optional density guess for the reference UHF.
@return SF excitation energies [eV] plus UCCSD energetics [Hartree].
@throws std::invalid_argument on a restricted reference, a
        non-converged SCF or UCCSD, or an empty SF manifold.
~~~~

**[249]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Closed-shell CC2. Mirrors `pyscf.cc.rccsd.RCCSD` with `cc2=True`.
~~~~

**[250]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
PySCF 2.14.0: `pyscf/cc/ccsd.py` `kernel` (`update_amps`, `run_diis`,
`energy`; `RCCSD.kernel` calls `CCSDBase.ccsd`) and `pyscf/cc/rccsd.py`
`update_amps` when `cc.cc2`, plus `energy`. The optimized
`ccsd.update_amps` raises on `cc2` and is not this residual. `eom_cc2`
stays a method of this object.
~~~~

**[251]** `include/atomiverse/cpu/scf/response.h`

~~~~text
Transplanted from PySCF, not re-derived:
- `pyscf.scf.stability.rhf_stability(mf)` — orbital stability is a
  function of the converged mean field, not a member of `scf.hf.RHF`
  beyond a thin delegate. The eigenvalues live on `Stability<RHF>`.
- `pyscf.tdscf.rhf.TDA(mf).kernel()` — CIS/TDA is `tdscf.TDA`, not
  `RHF.tda`. The class is `TDA<RHF>` (`tdhf.h`).
- `pyscf.hessian.rhf.Hessian(mf).kernel()` — the nuclear Hessian object
  holds `base = mf`. `pyscf.scf.cphf.solve` is a free function, not a
  method of `scf.hf.RHF`.
- Static polarizability is the electric-field instance of that same
  solver (`¹(A+B) U^F = −r^{vo}`), not an SCF method.
~~~~

**[252]** `include/atomiverse/cpu/scf/solvent.h`

~~~~text
Transplanted from `pyscf.solvent._attach_solvent`:
`SCFWithSolvent(mf, solvent)` copies the SCF object and stores the solvent
model on `WithSolvent`. The reaction field enters `get_veff` / `energy_elec`
of the wrapper, not fields of the base `RHF` class (`scf.hf.RHF` has no
`eps`). `undo_solvent` is unnecessary here: the unwrapped method is `mf`
before it is moved into `WithSolvent`.
~~~~

**[253]** `include/atomiverse/cpu/scf/stages/rohf_couple_stage.h`

~~~~text
**Convention (binding, user-ruled):** the PySCF canonical-ROHF projector
assembly (`pyscf/scf/rohf.py get_roothaan_fock`, PySCF 2.14.0), i.e. the
Guest–Saunders family of coupling coefficients:
~~~~

**[254]** `include/atomiverse/cpu/scf/stages/rohf_occupation_stage.h`

~~~~text
PySCF scf/rohf.py::_fill_rohf_occ. Resolve equal scores by
effective energy order, then preserve that order within each space.
~~~~

**[255]** `include/atomiverse/cpu/scf/xc_grid_engine.h`

~~~~text
@see PySCF numint.py for the reference algorithm.
~~~~

**[256]** `include/atomiverse/cpu/vibration/atomic_masses.h`

~~~~text
Mirrors `pyscf/data/elements.py::MASSES` (IUPAC-2013, isotope-averaged
standard atomic weights). A mass mismatch shifts every frequency
(`nu ~ m^(-1/2)`) — using 12.000 for carbon costs ~0.7 cm^-1 at
1500 cm^-1 — so the exact IUPAC-2013 values are mandatory.
~~~~

**[257]** `include/atomiverse/cpu/vibration/atomic_masses.h`

~~~~text
Values copied verbatim from PySCF `elements.MASSES`. Covers `Z = 1..18`
(H..Ar) — the range required by the vibrational test molecules and
typical organic chemistry. Extend the switch when heavier elements
are needed.
~~~~

**[258]** `include/atomiverse/cpu/vibration/hessian_diagonalizer.h`

~~~~text
Bound at `vib::Phase::diagonalize` at order +1 (last), after link 1's
`Symmetrize` (@ -1) and this spec's `MassWeighting` (@ 0). On the
finalize pass it computes the modes of PySCF
`pyscf/hessian/thermo.py::harmonic_analysis`:
~~~~

**[259]** `include/atomiverse/cpu/vibration/hessian_result.h`

~~~~text
Populated by `cpu::vib::Thermochem` during the `thermochem` pass,
a faithful port of PySCF `pyscf/hessian/thermo.py::thermo()`. All
quantities are reported in Hartree (Eh) / Eh/K, exactly as PySCF
`thermo()` does. Zero until the thermochemistry link runs, and zero
for good on the `Hessian::run_from_cartesian` path, which never runs
that pass.
~~~~

**[260]** `include/atomiverse/cpu/vibration/internal/rrho.h`

~~~~text
PySCF hessian/thermo.py::thermo. The same nine fields form the
contiguous CUDA result and the CPU workspace update.
~~~~

**[261]** `include/atomiverse/cpu/vibration/mass_weighting.h`

~~~~text
Verbatim port of the `mass_hess` line of PySCF
`pyscf/hessian/thermo.py::harmonic_analysis`:
@code
  mass_hess = einsum('pqxy,p,q->pqxy', hess, mass**-.5, mass**-.5)
@endcode
~~~~

**[262]** `include/atomiverse/cpu/vibration/nist_constants.h`

~~~~text
Mirrors `pyscf/data/nist.py` verbatim (CODATA-2014). The reference-port
fidelity rule applies: the raw constants below are the exact literals
PySCF uses, and the derived quantities (`HARTREE2J`, `au2hz`, the
`freq_au -> cm^-1` factor) are composed from them at compile time —
never a rounded magic literal. Any rounding drift in a constant shifts
computed frequencies by ~0.1 cm^-1, so the verbatim mirror is mandatory.
~~~~

**[263]** `include/atomiverse/cpu/vibration/nist_constants.h`

~~~~text
@brief Pi to double precision (matches PySCF's literal in nist.py HBAR).
~~~~

**[264]** `include/atomiverse/cpu/vibration/nist_constants.h`

~~~~text
Composed exactly as PySCF's `nist.HARTREE2J`, not the tabulated
`4.359744650e-18` literal, so derived quantities stay self-consistent.
~~~~

**[265]** `include/atomiverse/cpu/vibration/nist_constants.h`

~~~~text
`freq_wavenumber = freq_au * au2hz / LIGHT_SPEED_SI * 1e-2` — the
scalar factor `au2hz / LIGHT_SPEED_SI * 1e-2` as PySCF
`harmonic_analysis` computes it. It is always derived here from the
CODATA-2014 constants above, never written as a magic literal.
@return The freq_au-to-wavenumber conversion factor [cm^-1].
~~~~

**[266]** `include/atomiverse/cpu/vibration/normal_mode_writer.h`

~~~~text
Single responsibility (docs/developer/project-contract.md): this component performs I/O only.
The eigenvectors are taken from the shared workspace; un-mass-
weighting (`dx_i = mode_i / sqrt(m_i)`) is the only arithmetic, and
is the standard Cartesian-displacement form PySCF `norm_mode` uses.
~~~~

**[267]** `include/atomiverse/cpu/vibration/thermochem.h`

~~~~text
@file cpu/vibration/thermochem.h
@brief cpu::vib::Thermochem — harmonic-oscillator / rigid-rotor
       thermochemistry, a faithful port of PySCF
       `pyscf/hessian/thermo.py::thermo()`.
~~~~

**[268]** `include/atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh`

~~~~text
Transplanted from PySCF (read, not re-derived):
  - `pyscf.scf.hf.kernel` — stage order get_fock / eig / make_rdm1 /
    energy_tot / convergence
  - `pyscf.scf.uhf.make_rdm1` — P^σ = C_occ^σ (C_occ^σ)^T (occupation 1)
  - `pyscf.scf.uhf.get_veff` — V^σ = J[Pα+Pβ] − K[P^σ]
  - `pyscf.scf.uhf.energy_elec` — e1 = Tr(h Pα)+Tr(h Pβ),
    e2 = ½ Tr(Vα Pα)+½ Tr(Vβ Pβ)
  - `pyscf.scf.uhf.get_occ` — lowest n_α / n_β eigenvectors
  - `pyscf.scf.uhf.get_fock` — per-spin level shift after DIIS
  - `pyscf.scf.uhf.UHF.init_guess_by_minao` — dma = dmb = ½ P_MINAO
    (open shell: `_break_dm_spin_symm` is a no-op). Hcore is the fallback
    when an element has no MINAO table.
  - `pyscf.scf.diis.CDIIS.update` — one Pulay solve for both spin errors
  - `pyscf.grad.uhf.grad_elec` / `get_veff` / `make_rdm1e` — forces
~~~~

**[269]** `include/atomiverse/cuda/scf/uhf.cuh`

~~~~text
PySCF sources read for this type: `scf/uhf.py` (`make_rdm1`, `get_veff`,
`energy_elec`, `get_fock`, `get_occ`, `init_guess_by_minao`), `scf/hf.py`
(`init_guess_by_minao`, `kernel`), `grad/uhf.py` (`grad_elec`, `get_veff`,
`make_rdm1e`). The device loop starts from the spin-averaged MINAO density
(open-shell `_break_dm_spin_symm` is a no-op). Overlap projection of that
guess uses device overlap integrals and a device Cholesky solve. Only
geometry-independent element constants are uploaded at setup. An element
without a MINAO table keeps the core-Hamiltonian start.
`scf/dhf.py`, `pbc/scf/khf.py`, `x2c/sfx2c1e_grad.py`, `df/df_jk.py`, and
`hessian/rhf.py` are different products and are not members.
~~~~

**[270]** `python/src/atomiverse/vibration.py`

~~~~text
Units
-----
Frequencies [cm⁻¹]; Hessian [eV/Å²]; energies (ZPE, U, H, G) [Hartree];
entropies [Hartree/K]; temperature [run temperature]; pressure [run pressure]; positions [Å];
forces [eV/Å]; masses [amu]. The thermochemistry is in atomic units because
it is a faithful port of PySCF's ``thermo()``; 1 Hartree = 27.211386 eV.
(The Hessian stays in the engine's own eV/Å² — the mass-weighting step
converts internally on its way to the frequencies.)
~~~~

**[271]** `src/cpu/linalg/density.cpp`

~~~~text
@file cpu/linalg/density.cpp
Density product adapted from PySCF 2.15.1, pyscf/scf/hf.py:879-892,
make_rdm1; Copyright PySCF Developers, Apache-2.0.
~~~~

**[272]** `src/cpu/linalg/internal/diis_mixer.cpp`

~~~~text
@file cpu/linalg/internal/diis_mixer.cpp
Transplanted from PySCF 2.15.1 scf/diis.py:40-127 and
lib/diis.py:141-279 (CDIIS, physical slots, bordered solve), Apache-2.0.
Product execution: lib/numpy_helper.py:ddot/_dgemm and
lib/np_helper/{npdot.c:NPdgemm,omp_reduce.c:NPomp_split}; same version/license.
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
Licensed under the Apache License, Version 2.0; see
https://www.apache.org/licenses/LICENSE-2.0 . Distributed WITHOUT WARRANTIES
OR CONDITIONS OF ANY KIND, express or implied.
~~~~

**[273]** `src/cpu/observe/density.cpp`

~~~~text
Basis data comes from the canonical auto-generated STO-3G table
(`scf/basis_data/sto3g.h`, PySCF bit-for-bit) resolved through the
shared builder `scf::build_shell_list`, and grid-point evaluation
uses the shared `scf::eval_basis` (`scf/basis_eval.h`) -- the same
path the cube writers use. No basis constants are duplicated here.
~~~~

**[274]** `src/cpu/scf/casscf.cpp`

~~~~text
Transplanted from PySCF 2.14.0 (not re-derived):
- `pyscf/mcscf/__init__.py` `CASSCF` builds `mc1step.CASSCF(mf, ncas, nelecas)`
- `pyscf/mcscf/mc1step.py` `kernel` is the macro cycle
- `casci` is the active-space CI
- `gen_g_hop` is the orbital gradient (antisymmetric generalized Fock)
- `rotate_mo` applies the stored rotation
The generator uses inverse BFGS and local symmetric rank-one updates. The product iteration is `CASSCF` (`Driver<mc::Phase>`).
~~~~

**[275]** `src/cpu/scf/ccsd_spatial.cpp`

~~~~text
One amplitude iteration, not the loop. PySCF 2.14.0
`pyscf/cc/rccsd.py` `update_amps` (Hirata et al., J. Chem. Phys. 120,
2581 (2004) Eqs. 35–36) is `CcsdSpatialCycle::update`. `cc2` selects
that function's `if cc.cc2` doubles residual; singles stay full CCSD.
`energy` is `rccsd.energy`. `pyscf/cc/ccsd.py` `kernel` orders those
with `CCSD.run_diis` — the mix stage — and does not decide convergence
here. `RCCSD.kernel` delegates to `CCSDBase.ccsd`. The product loops
are `cpu::scf::CCSD` and `cpu::scf::CC2` (`Driver<cc::Phase>`).
~~~~

**[276]** `src/cpu/scf/ccsd_spatial.cpp`

~~~~text
`pyscf/cc/ccsd.py` `CCSD.run_diis`: extrapolate, or keep the Jacobi
amplitudes when DIIS is off (same fixed point).
~~~~

**[277]** `src/cpu/scf/ccsd_spatial.cpp`

~~~~text
`pyscf/cc/rccsd.py` `energy`: Σ τ_ijab [2(ia|jb) − (ib|ja)].
~~~~

**[278]** `src/cpu/scf/ccsd_triples.cpp`

~~~~text
Canonical RHF form of PySCF cc/ccsd_t_slow.py get_w, get_v and r3.
F_vo vanishes. Pack once so each virtual triple needs only O(o^3)
private storage, irrespective of the number of virtuals.
~~~~

**[279]** `src/cpu/scf/complex_ghf.cpp`

~~~~text
PySCF 2.14.0 `pyscf/scf/ghf.py` (`GHF.get_hcore`, `get_ovlp`, `get_jk`,
`get_veff`, `get_occ`, `x2c1e`) and `pyscf/scf/hf.py` (`kernel`,
`energy_elec`, `energy_tot`). CDIIS is the mix stage. The residual is
|ΔE|; two successive steps inside `tol` is the convergence requirement.
The method does not assign convergence.
~~~~

**[280]** `src/cpu/scf/dhf.cpp`

~~~~text
PySCF 2.14.0 `pyscf/scf/dhf.py` (`DHF.get_hcore`, `get_ovlp`,
`get_jk_coulomb`, `get_occ`, `energy_elec`, `kernel`) and
`pyscf/scf/hf.py` (`kernel`, `get_fock`, `eig`, `make_rdm1`,
`energy_elec`, `energy_tot`). CDIIS is the mix stage. The residual is
|ΔE|; two successive steps inside `tol` is the convergence requirement.
The method does not assign convergence.
~~~~

**[281]** `src/cpu/scf/eom_ea_ccsd.cpp`

~~~~text
Nooijen and Bartlett, JCP 102, 3629 (1995). Spatial indices follow
PySCF cc/rintermediates.py and cc/eom_rccsd.py:eaccsd_matvec.
~~~~

**[282]** `src/cpu/scf/eom_ip_ccsd.cpp`

~~~~text
Restricted IP and EA intermediates, PySCF cc/rintermediates.py.
~~~~

**[283]** `src/cpu/scf/grid.cpp`

~~~~text
@file cpu/scf/grid.cpp
@brief Molecular integration grid with radial and Lebedev quadrature and Becke cells.
Batched partition/response transplanted from PySCF 2.15.1 dft/gen_grid.py,
lib/dft/grid_basis.c VXCgen_grid, and grad/rks.py grids_response_becke.
Copyright 2014-2022 The PySCF Developers. Licensed under Apache-2.0.
http://www.apache.org/licenses/LICENSE-2.0
~~~~

**[284]** `src/cpu/scf/grid.cpp`

~~~~text
PySCF 2.15.1 dft/radi.py, _treutler_ahlrichs_xi (H through Rn).
~~~~

**[285]** `src/cpu/scf/grid.cpp`

~~~~text
PySCF 2.15.1 data/radii.py, BRAGG. Entries not listed here use the same
Angstrom values as the legacy table. Use PySCF's Bohr conversion
because the absolute radius sets the pruning boundaries.
~~~~

**[286]** `src/cpu/scf/grid.cpp`

~~~~text
The atomic-size adjustment is grid-level dependent:
  - GridLevel::SG0 / SG1 use the *original Becke 1988* heteronuclear
    adjustment of the Domain basis: chi = R_A/R_B, u = (chi-1)/(chi+1),
    a = u/(u^2-1), clamped to |a| <= 1/2. (Audited against the spec
    formula -- no discrepancy; SG0 stays bit-for-bit identical.)
  - GridLevel::MatchPySCF uses PySCF's default `treutler_atomic_radii_
    adjust` (JCP 102, 346 (1995)): with rad = sqrt(BRAGG_RADII[Z]),
    a_ij = (1/4)(rad_j/rad_i - rad_i/rad_j), clamped to |a| <= 1/2.
    This is what PySCF's level=3 grid actually applies, so MatchPySCF
    reproduces it exactly.
In all cases the adjustment is nu = mu + a (1 - mu^2).
~~~~

**[287]** `src/cpu/scf/grid.cpp`

~~~~text
PySCF 2.15.1 lib/dft/grid_basis.c, VXCgen_grid.
~~~~

**[288]** `src/cpu/scf/grid.cpp`

~~~~text
MatchPySCF: faithful port of PySCF's nwchem_prune for the level=3
grid (pyscf/dft/gen_grid.py).
~~~~

**[289]** `src/cpu/scf/grid.cpp`

~~~~text
PySCF 2.15.1 lib/dft/grid_basis.c, VXCgen_grid (Apache-2.0).
Keep atom-pair and atom-reduction order; SIMD lanes are independent points.
~~~~

**[290]** `src/cpu/scf/grid.cpp`

~~~~text
PySCF 2.15.1 dft/gen_grid.py, RAD_GRIDS[3] / _default_rad.
~~~~

**[291]** `src/cpu/scf/grid.cpp`

~~~~text
Legacy partition has a different pair orientation. Response always uses
the lower triangle, as in PySCF grad/rks.py.
~~~~

**[292]** `src/cpu/scf/grid.cpp`

~~~~text
PySCF 2.15.1 grad/rks.py grids_response_becke/gen_grid_partition.
512-point SoA scratch is allocated once per worker and reused. Nothing
scales with the full molecular grid except the requested output itself.
~~~~

**[293]** `src/cpu/scf/grid.cpp`

~~~~text
Verbatim port of PySCF's grids_response_becke / gen_grid_partition
(pyscf/grad/rks.py) and get_smooth_function_derivative, restricted to the
original_becke switching scheme.
~~~~

**[294]** `src/cpu/scf/internal/cart2sph.cpp`

~~~~text
l = 4 — rows xxxx,xxxy,xxxz,xxyy,xxyz,xxzz,xyyy,xyyz,xyzz,xzzz,
             yyyy,yyyz,yyzz,yzzz,zzzz; cols m = -4..+4. Digit-exact
copy of `pyscf.gto.mole.cart2sph(4, normalized='sp')` (PySCF
2.14.0), exercised end-to-end against PySCF spherical 2-center
integrals by tests/cpu/scf/test_density_fitting.cpp. g shells
also occur in def2-TZVPPD orbital bases.
~~~~

**[295]** `src/cpu/scf/internal/complex_ghf.cpp`

~~~~text
PySCF functions transplanted (contracted basis, xuncontract=False):
  ghf.get_jk, ghf.get_hcore, ghf.get_ovlp, ghf.get_occ, ghf.get_veff
  hf.energy_elec, hf.make_rdm1
  x2c.SpinOrbitalX2CHelper.get_hcore
  x2c._block_diag, x2c._sigma_dot, x2c._x2c1e_get_hcore
dhf.get_hcore supplies the same modified-Dirac block layout in the
j-adapted basis; the spin-orbital form is _x2c1e_get_hcore.
hessian.rhf.hess_elec and df.df_jk.density_fit are not this product.
~~~~

**[296]** `src/cpu/scf/internal/core_derivatives.cpp`

~~~~text
Transplanted/adapted from libcint v6.2.0 src/g1e.c (CINTg1e_ovlp,
CINTg1e_nuc, CINTnabla1{i,j}_1e), src/g2e.c CINTnabla1i_2e,
src/cint1e.c CINT1e_loop and src/autocode/{intor1,grad1}.c kinetic,
ipkin, ipnuc, iprinv. Copyright (C) 2013- Qiming Sun
<osirpt.sun@gmail.com>, Apache-2.0. Signs/assembly: PySCF 2.15.1
pyscf/grad/rhf.py get_hcore,hcore_generator,grad_nuc; Copyright PySCF
Developers, Apache-2.0. Source fingerprints in core_derivatives.json.
Adaptations: shared value/derivative recurrences, row-major shell blocks,
bounded angular-class CPU batches, explicit center identities, direct P
reduction. No atom scatter and no runtime dependency on either oracle.
~~~~

**[297]** `src/cpu/scf/internal/cvs_eom_ip.cpp`

~~~~text
Restricted IP equations of Nooijen and Snijders, JCP 102, 1681.
Index conventions follow PySCF 2.15.1 cc/rintermediates.py and
cc/eom_rccsd.py:ipccsd_matvec. ERIs are in chemists' order.
~~~~

**[298]** `src/cpu/scf/internal/dhf.cpp`

~~~~text
Read from pyscf/scf/dhf.py (PySCF 2.14.0): `DHF.get_hcore`,
`get_ovlp`, `get_occ`, `energy_elec`, `get_jk_coulomb`
(`_call_veff_llll`, `_call_veff_ssll`), and `DHF.kernel` (which calls
`pyscf/scf/hf.py` `kernel`: `get_fock`, `eig`, `make_rdm1`,
`energy_tot`). j-coefficients are `sph.sph2spinor` for l = 0 and
l = 1 (pyscf/symm/sph.py), pinned to the values that library prints.
(SS|SS) is omitted: on H2 it changes the total by ~1e-11 Ha. No Gaunt
or Breit term. This translation unit does not decide convergence.
~~~~

**[299]** `src/cpu/scf/internal/ecp_integrals.cpp`

~~~~text
Numerical scheme (validated to ~3e-13 absolute against PySCF 2.14.0
`mol.intor('ECPscalar')`, see tests/cpu/scf/test_ecp_potential.cpp):
  * All Bessel factors enter as M_l(x) = e^{−x} i_l(x), so every radial
    integrand is r^p · M · M · exp(−α(r−|A'|)² − β(r−|B'|)² − ζr²) with a
    non-positive exponent — no overflow, no cancellation at high l.
  * M_l: all-positive-term power series for x < 20; normalized downward
    recursion (Miller) anchored at M_0(x) = −expm1(−2x)/(2x) for x ≥ 20.
  * Radial quadrature: per Gaussian term, 128-point Gauss–Legendre on
    [max(0, r* − 9σ), r* + 9σ], r* = (k_A + k_B)/(2γ_tot),
    σ = 1/√γ_tot — the integrand is an entire function times a Gaussian
    of width σ, for which this converges far below the 1e-10 target
    (PySCF uses a separate adaptive radial rule; it is not transplanted here).
  * Angular integrals reuse ATV::real_spherical_harmonics_normalized and
    the exact sphere_monomial_integral; sums run over complete m/μ sets,
    so the m-ordering convention of the harmonics is immaterial.
~~~~

**[300]** `src/cpu/scf/internal/ecp_integrals.cpp`

~~~~text
PySCF 2.15.1 lib/gto/nr_ecp.c, ECPtype1_cart/ECPtype2_cart:
assemble radial factors once per shell pair, then contract the Cartesian
angular factors. Keep the existing per-term Gauss–Legendre rule.
~~~~

**[301]** `src/cpu/scf/internal/ecp_integrals.cpp`

~~~~text
Transplanted from PySCF 2.15.1 lib/gto/nr_ecp_deriv.c: _uncontract_bas,
_deriv1_cart, _l_down, _l_up (Copyright 2014-2018 The PySCF Developers,
Apache-2.0). Licensed under the Apache License, Version 2.0;
http://www.apache.org/licenses/LICENSE-2.0 . Unless required by applicable
law or agreed to in writing, distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
Oracle pins and source hashes: tools/pyscf_oracle/pin_gaussian_ecp.py.
Unlike PySCF's CINTcommon_fac_sp convention, pair_center consumes raw
Cartesian monomials with the ORIGINAL normalized primitive coefficients.
Keeping those coefficients on the shifted shells absorbs the oracle's
s/p normalization ratios: lower = l_d, upper = -2*alpha. The exponent
weighting is applied before contraction, never to a contracted exponent.
~~~~

**[302]** `src/cpu/scf/internal/ecp_integrals.cpp`

~~~~text
PySCF 2.15.1 grad/rhf.py get_hcore/hcore_generator, Apache-2.0,
Copyright 2014-2020 The PySCF Developers: -ipnuc on owned bra rows,
+iprinv for the ECP atom, then add the ket transpose. This includes
center motion by translation, independently for every ECP center.
~~~~

**[303]** `src/cpu/scf/internal/exact_jk_direct.cpp`

~~~~text
Screened block scheduling, reordered shell densities and bounded JKArray
accumulation/write-back transplanted from PySCF 2.15.1 (Apache-2.0):
lib/vhf/nr_direct.c: CVHFshls_block_partition, CVHFdot_nrs8,
CVHFnr_direct_drv, CVHFallocate_and_reorder_dm, CVHFallocate_JKArray;
lib/vhf/nr_direct_dot.c: nrs8_ji_s2kl, nrs8_li_s1kj,
JKOperator_write_back; lib/vhf/optimizer.c: shell/block prescreening.
Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
Adaptation: ATV column-major outputs; conservative maximum bounds at both
block and shell levels; interleaved channels and 16 bounded 32-AO tiles.
Value integrals, Rys roots and attenuation remain in the existing evaluator.
~~~~

**[304]** `src/cpu/scf/internal/gradient.cpp`

~~~~text
PySCF grad/rks.py get_vxc_full_response (MGGA), _tau_grad_dot_,
and grad/uks.py: contract AO Hessians with gradient-density products.
Copyright 2014-2019 The PySCF Developers, Apache-2.0.
Bound AO workspace independently of the total molecular grid size.
~~~~

**[305]** `src/cpu/scf/internal/gradient.cpp`

~~~~text
ROHF / ROKS energy-weighted density (PySCF grad/rohf.py
`make_rdm1e`, shared by dft/rks_grad for ROKS):
  W = O_a·F_a·O_a + O_b·F_b·O_b
where F_a/F_b are the SPIN Fock matrices at the converged density
(NOT the effective Roothaan Fock, NOT Σ ε_i C C^T — that is ~7×
wrong for ROHF and likewise wrong for ROKS), and O_a/O_b are the
occupied-α / doubly-occupied MO projectors. Rebuild spin Focks
here: HF for ROHF, KS (J + Vxc_σ ± hybrid K) for ROKS.
hybrid_alpha_override = -1 → method default exchange fraction.
~~~~

**[306]** `src/cpu/scf/internal/gradient.cpp`

~~~~text
Analytic ECP term Tr[P dU/dR]. P is Pa+Pb for the UKS path;
Pulay/density response remains in the common gradient above.
PySCF 2.15.1 grad/rhf.py hcore_generator/grad_elec and grad/uhf.py
grad_elec. Copyright 2014-2020 The PySCF Developers, Apache-2.0.
~~~~

**[307]** `src/cpu/scf/internal/krhf_fermi.cpp`

~~~~text
PySCF 2.15.1 pbc/scf/smearing.py _SmearingKSCF.get_occ and
scf/smearing.py _fermi_smearing_occ, _smearing_optimize, _get_entropy.
~~~~

**[308]** `src/cpu/scf/internal/level_shift.cpp`

~~~~text
@file cpu/scf/internal/level_shift.cpp
@brief Saunders–Hillier virtual-orbital level shift implementation.
PySCF 2.15.1 scf/hf.py:805-825 and scf/uhf.py:get_fock, Apache-2.0.
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
~~~~

**[309]** `src/cpu/scf/internal/nuclear_recurrence.h`

~~~~text
Transplanted/adapted from libcint v6.2.0 src/g1e.c (CINTg1e_ovlp,
CINTg1e_nuc, CINTnabla1{i,j}_1e), src/g2e.c CINTnabla1i_2e,
src/cint1e.c CINT1e_loop and src/autocode/{intor1,grad1}.c kinetic,
ipkin, ipnuc, iprinv. Copyright (C) 2013- Qiming Sun
<osirpt.sun@gmail.com>, Apache-2.0. Signs/assembly: PySCF 2.15.1
pyscf/grad/rhf.py get_hcore,hcore_generator,grad_nuc; Copyright PySCF
Developers, Apache-2.0. Source fingerprints in core_derivatives.json.
~~~~

**[310]** `src/cpu/scf/internal/one_electron.cpp`

~~~~text
Each canonical pair owns both matrix blocks. As in PySCF
lib/gto/fill_int2c.c GTOint2c, distribute shell rows dynamically.
~~~~

**[311]** `src/cpu/scf/internal/one_electron.cpp`

~~~~text
Shell-pair scheduling: PySCF 2.15.1 lib/gto/fill_int2c.c GTOint2c
(Apache-2.0). Local bra/ket transformation: libcint 6.2.0
src/cart2sph.c c2s_sph_1e (Apache-2.0, Copyright Qiming Sun).
Source hashes: tests/cpu/scf/pins/def2_tzvppd_overlap.json.
~~~~

**[312]** `src/cpu/scf/internal/one_electron.cpp`

~~~~text
Shell-pair overlap and independent center derivatives: libcint v6.2.0
src/g1e.c CINTinit_int1e_EnvVars/CINTg1e_index_xyz/CINTg1e_ovlp/
CINTnabla1i_1e/CINTnabla1j_1e; src/autocode/grad1.c ipovlp/ovlpip;
src/cint1e.c CINT1e_loop; src/optimizer.c CINTset_pairdata;
src/cart2sph.c c2s_sph_1e. Apache-2.0.
Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
Scheduling/scratch: PySCF 2.15.1 lib/gto/fill_int2c.c GTOint2c;
frozen spin-summed W: grad/rhf.py grad_elec, grad/uhf.py grad_elec.
PySCF is Apache-2.0. ATV adaptation: source-order p/q contraction,
row-major outputs, stored normalized c2s, explicit shell IDs, no screening.
~~~~

**[313]** `src/cpu/scf/internal/scf_moments.cpp`

~~~~text
@file cpu/scf/internal/scf_moments.cpp
Transplanted/adapted from libcint v6.2.0 src/g1e.c CINTg1e_ovlp,
CINTx1j_1e; src/g1e.h G1E_RCJ; src/autocode/intor1.c int1e_r/int1e_rr.
Copyright (C) 2013 Qiming Sun <osirpt.sun@gmail.com>. Apache-2.0.
PySCF 2.15.1 scf/hf.py dip_moment/quad_moment (Apache-2.0): retain
nuc_q-elec_q BEFORE its division by two and traceless transform.
Adaptations: fixed f+2 tables, engine-normalized coefficients, fused nine
operators, triangular shell-pair contraction, one Cartesian density dual.
~~~~

**[314]** `src/cpu/scf/internal/selected_ci.cpp`

~~~~text
Selection semantics from PySCF 2.15.1 fci/selected_ci.py (enlarge_space,
kernel_float_space), direct_spin1.absorb_h1e and lib/mcscf/select_ci.c
(SCIselect_strs). Physical H uses spin-factorized Slater-Condon links.
~~~~

**[315]** `src/cpu/scf/internal/stability.cpp`

~~~~text
PySCF scf/stability.py and soscf/newton_ah.py: half-density D
gives the normalized action 2J(D+D^T)-K(D+D^T) for singlets.
~~~~

**[316]** `src/cpu/scf/internal/two_electron_gradient.cpp`

~~~~text
  dE_2e/dR = dJ/dR - alpha_hf * dK/dR  (PySCF grad/rks.py: vk *= hyb).
~~~~

**[317]** `src/cpu/scf/internal/uccsd_cycle.cpp`

~~~~text
@brief Canonical UHF CCSD. Gauss & Stanton, JCP 103, 3561 (1995),
Table III. Packed increments follow PySCF cc/uccsd.py::amplitudes_to_vector.
~~~~

**[318]** `src/cpu/scf/krhf.cpp`

~~~~text
PySCF 2.14.0 `pyscf/pbc/scf/khf.py` (`KRHF`, `KSCF.get_fock`,
`energy_elec`, `eig`, `make_rdm1`) and `pyscf/scf/hf.py` `kernel`.
DIIS stays off (`get_fock` diis=None), so the mix stage is the identity
and finite-temperature convergence checks |ΔA| and occupation change.
~~~~

**[319]** `src/cpu/scf/kuhf.cpp`

~~~~text
PySCF 2.14.0 `pyscf/pbc/scf/kuhf.py` (`KUHF.nelec`, `get_veff`,
`get_occ`, `energy_elec`, `eig`), `pyscf/pbc/scf/khf.py` `KSCF.eig`,
and `pyscf/scf/hf.py` `kernel`. DIIS stays off (`get_fock` diis=None),
so the mix stage is the identity and the only residual is |ΔE|.
~~~~

**[320]** `src/cpu/scf/minao_data.cpp`

~~~~text
Generated by tools/gen_minao_data.py from PySCF 2.15.1 ano.dat.
ANO-RCC (Basis Set Exchange v0). See regressions/scf/uhf/REFERENCE.md.
~~~~

**[321]** `src/cpu/scf/npa.cpp`

~~~~text
All-electron shell counts (s,p,d,f) by inclusive upper Z, grouped
from PySCF 2.15.1 data/elements.py N_CORE[_VALENCE]_SHELLS
(Copyright 2014-2020 The PySCF Developers, Apache-2.0).
~~~~

**[322]** `src/cpu/scf/rys_eri.cpp`

~~~~text
Direct shell-response scheduling/digest transplanted from PySCF 2.15.1,
grad/rhf.py get_j/get_k/grad_elec and lib/vhf/nr_direct.c
CVHFshls_block_partition/CVHFnr_direct_drv. Apache-2.0,
Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
Screening: PySCF 2.15.1 lib/vhf/hessian_screen.c, Apache-2.0,
Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
Geometry pairs/layouts follow libcint v6.2.0 optimizer.c (provenance above).
No molecular dERI tensor or atomic-ownership assignment is formed.
~~~~

**[323]** `src/cpu/scf/slater_determinant.cpp`

~~~~text
@file cpu/scf/slater_determinant.cpp
Occupied selection and one-sided weighting transplanted from PySCF
2.15.1, pyscf/scf/hf.py:879-892 and pyscf/scf/uhf.py:191-206,
make_rdm1; Copyright PySCF Developers, Apache-2.0.
~~~~

**[324]** `src/cpu/scf/tdhf.cpp`

~~~~text
A single coordinate can converge in the wrong symmetry sector.
As in PySCF tdscf/rhf.py:TDA.get_init_guess, include the entire
near-degenerate frontier. With neither Coulomb nor exchange the
triplet diagonal is exactly the independent-particle gap.
~~~~

**[325]** `src/cpu/scf/tdhf.cpp`

~~~~text
PySCF tdscf/uhf.py get_ab/add_hf_: (ia|jb) - (ij|ab)
within each spin. Release the transformed blocks before the next spin.
~~~~

**[326]** `src/cpu/vibration/hessian_diagonalizer.cpp`

~~~~text
@file cpu/vibration/hessian_diagonalizer.cpp
@brief cpu::vib::HessianDiagonalizer — based on PySCF
       `pyscf/hessian/thermo.py::harmonic_analysis`.
~~~~

**[327]** `src/cuda/scf/ccsd.cu`

~~~~text
@file cuda/scf/ccsd.cu
@brief Spatial RCCSD, following PySCF cc/rccsd.py and cc/rintermediates.py.
~~~~

**[328]** `src/cuda/scf/delta_scf.cu`

~~~~text
@file cuda/scf/delta_scf.cu
@brief Device MOM/IMOM selection (PySCF scf/addons.py:mom_occ_) and
first accepted canonical UHF state for each side of a vertical promotion.
~~~~

**[329]** `src/cuda/scf/device_integrals.cu`

~~~~text
PySCF `scf.hf.get_jk` calls `scf._vhf.direct` with `intor='int2e_cart'`
(`pyscf/scf/hf.py` get_veff = J − ½K). One McMurchie–Davidson quartet
(`native::eri_prim` / libcint `int2e_cart`). Every angular order reuses
the shared stable Boys sequence: upward recurrence alone is unstable
at small arguments even for s/p quartets. No second primitive loop and
no host ERI fill.
~~~~

**[330]** `src/cuda/scf/kuhf.cu`

~~~~text
@file cuda/scf/kuhf.cu
@brief FFTDF KUHF. See regressions/scf/periodic-hf/REFERENCE.md and
PySCF pbc/df/fft_jk.py get_j_kpts, get_k_kpts and pbc/scf/kuhf.py.
~~~~

**[331]** `src/cuda/scf/selected_ci.cu`

~~~~text
PySCF 2.15.1 selected_ci.enlarge_space, kernel_float_space and
lib/mcscf/select_ci.c SCIselect_strs. See regressions/scf/selected-ci.
~~~~

**[332]** `src/cuda/scf/tdhf.cu`

~~~~text
PySCF tdscf/uhf.py:get_ab/add_hf_. Each thread owns one lower entry.
Coulomb initializes it (including the gap), then exchange subtracts.
~~~~

**[333]** `src/cuda/scf/uccsd.cu`

~~~~text
Gauss–Stanton spin-orbital equations, as in cpu/scf/internal/uccsd_cycle.cpp.
PySCF cc/uccsd.py: update_amps, energy, amplitudes_to_vector.
~~~~

**[334]** `src/cuda/vibration/hessian.cu`

~~~~text
Convert each eigenvalue once and accumulate the positive-mode terms
of PySCF hessian/thermo.py::thermo in the same pass.
~~~~

## libcint

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/core/gto.h` | cites | not stated | not stated | not stated | 205 |
| `include/atomiverse/cpu/scf/internal/core_derivatives.h` | cites | `g1e.c`, `/cint1e.c`, `autocode/{intor1,grad1}.c` | v6.2.0 | Apache-2.0 | 228 |
| `include/atomiverse/cpu/scf/internal/eri_derivatives.h` | cites | `src/optimizer.c`, `src/cint2e.c` | v6.2.0, 42ec76d6b57d8f0de8e515109c809f67e52040eb | Apache-2.0 | 230 |
| `include/atomiverse/cpu/scf/internal/overlap_derivatives.h` | transplanted | `src/g1e.c`, `src/autocode/grad1.c`, `src/cint1e.c`, `src/optimizer.c`, `src/cart2sph.c` | v6.2.0 | Apache-2.0 | 236 |
| `include/atomiverse/cpu/scf/internal/scf_moments.h` | transplanted | `src/g1e.c`, `src/autocode/intor1.c` | v6.2.0 | Apache-2.0 | 239 |
| `include/atomiverse/cpu/scf/rys_eri.h` | ported from | not stated | not stated | not stated | 335 |
| `include/atomiverse/cpu/scf/rys_roots.h` | namespaced copy | `rys_roots.c` | not stated | BSD-2-Clause | 336 |
| `src/cpu/scf/internal/core_derivatives.cpp` | transplanted/adapted | `src/g1e.c`, `src/g2e.c`, `src/cint1e.c`, `src/autocode/{intor1,grad1}.c` | v6.2.0 | Apache-2.0 | 296 |
| `src/cpu/scf/internal/ecp_integrals.cpp` | transplanted | not stated | not stated | Apache-2.0 | 301 |
| `src/cpu/scf/internal/nuclear_recurrence.h` | transplanted/adapted | `src/g1e.c`, `src/g2e.c`, `src/cint1e.c`, `src/autocode/{intor1,grad1}.c` | v6.2.0 | Apache-2.0 | 309 |
| `src/cpu/scf/internal/one_electron.cpp` | transplanted | `src/cart2sph.c`, `src/g1e.c`, `src/autocode/grad1.c`, `src/cint1e.c`, `src/optimizer.c` | v6.2.0, 6.2.0 | Apache-2.0 | 311, 312, 337 |
| `src/cpu/scf/internal/scf_moments.cpp` | transplanted/adapted | `src/g1e.c`, `src/autocode/intor1.c` | v6.2.0 | Apache-2.0 | 313 |
| `src/cpu/scf/native_integrals.cpp` | transplanted | `test_native_integrals.cu`, `src/cint1e.c`, `src/g1e.c`, `src/optimizer.c` | v6.2.0 | Apache-2.0 | 338, 339 |
| `src/cpu/scf/rys_eri.cpp` | ported, ports, follows, mirrors, transplanted | `src/g2e.c`, `src/optimizer.c`, `src/cint2e.c`, `src/autocode/grad2.c`, `optimizer.c` | v6.2.0, 42ec76d6b57d8f0de8e515109c809f67e52040eb | Apache-2.0 | 322, 340, 341, 342, 343, 344, 345 |
| `src/cpu/scf/rys_roots.cpp` | namespaced copy, copied verbatim | `src/rys_roots.c`, `src/roots_for_x0.dat` | not stated | BSD-2-Clause | 346, 347, 348 |
| `src/cpu/scf/rys_roots_iterative.cpp` | namespaced port | `src/rys_wheeler.c`, `src/fmt.c`, `src/rys_roots.c`, `src/find_roots.c`, `find_roots.c`, `fmt.c` | not stated | BSD-2-Clause | 349, 350, 351, 352, 353, 354, 355, 356 |
| `src/cpu/scf/rys_roots_iterative.h` | ported from | `src/rys_roots.c`, `src/fmt.c`, `src/find_roots.c` | not stated | BSD-2-Clause | 357, 358 |
| `src/cuda/scf/device_integrals.cu` | cites | not stated | not stated | not stated | 329 |

**[335]** `include/atomiverse/cpu/scf/rys_eri.h`

~~~~text
Data flow per shell quartet (A B | C D):
  1. For each primitive-pair quartet (p,q,r,s):
       a. Compute bra/ket Gaussian-product centres P, Q and the Boys
          parameter x = ρ·|P-Q|².
       b. Call native::rys_roots(nroots, x, u, w) — closed-form
          piecewise polynomial approximation ported from libcint.
       c. Per root, form the 9 Rys coefficients b00, b10, b01,
          c00{xyz}, c0p{xyz}.
       d. Build the 2D Rys intermediate gx[i][k], gy[i][k], gz[i][k]
          via the standard Obara–Saika-style recurrence along the
          bra (i) and ket (k) axes — see `CINTg0_2e_2d` in libcint.
  2. Apply the 2D→4D HRR to shift angular momentum from
     (li+lj, 0 | lk+ll, 0) → (li, lj | lk, ll). HRR is a pure
     geometric transform and does not depend on the primitive
     quartet.
  3. For each Cartesian component tuple (a, b, c, d), assemble the
     contracted ERI as
         ERI(a,b,c,d) = Σ_root gx(...) · gy(...) · gz(...)
     and scatter into `out` with the primitive coefficient product.
~~~~

**[336]** `include/atomiverse/cpu/scf/rys_roots.h`

~~~~text
Implementation is a namespaced copy of libcint's rys_roots.c (BSD-2,
Copyright (c) 2012 Qiming Sun). nroots 1..5 use the closed-form
rys_root1..5 branches (d-shells, Ltot ≤ 8); nroots 6 through 9 use the
iterative modified-Gram-Schmidt finder (f/g shells, Ltot up to 17).
~~~~

**[337]** `src/cpu/scf/internal/one_electron.cpp`

~~~~text
Transplanted from libcint v6.2.0 src/cart2sph.c, s/p/d/f_bra_cart2spheric
and _ket_cart2spheric (Apache-2.0).
Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
The explicit nonzero expressions are unchanged; coefficients come from
ATV's normalized row-major local c2s, rather than libcint's raw g_c2s.
Strides adapt libcint's column-major bra/ket loops to ATV row-major output.
~~~~

**[338]** `src/cpu/scf/native_integrals.cpp`

~~~~text
Validated element-by-element against libcint in test_native_integrals.cu.
~~~~

**[339]** `src/cpu/scf/native_integrals.cpp`

~~~~text
Transplanted from libcint v6.2.0 (Apache-2.0), src/cint1e.c
CINT1e_loop/CINTgout1e, src/g1e.c CINTg1e_ovlp/CINTg1e_index_xyz,
and src/optimizer.c CINTset_pairdata/CINTOpt_log_max_pgto_coeff.
Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
Source SHA256 values are recorded in def2_tzvppd_overlap.json.
ATV coefficients already include physical primitive normalization; keep
that convention and the caller's additive Cartesian output unchanged.
~~~~

**[340]** `src/cpu/scf/rys_eri.cpp`

~~~~text
Implements `native::rys_eri_block` using the same 2D-VRR and HRR
algebra as libcint (see its `src/g2e.c`). The only dependency on
libcint is the closed-form Rys roots generator, which has been
ported into native code under `native::rys_roots` (see
rys_roots.cpp).
~~~~

**[341]** `src/cpu/scf/rys_eri.cpp`

~~~~text
Ports libcint's `CINTg0_2e_2d` almost verbatim, adapted to our layout.
On entry, gx[root] = gy[root] = 1 and gz[root] = weight[root] * fac.
Builds g[root + i*di + k*dk] for i ∈ [0, nmax], k ∈ [0, mmax].
~~~~

**[342]** `src/cpu/scf/rys_eri.cpp`

~~~~text
Pair geometry follows libcint CINTset_pairdata (provenance below).
~~~~

**[343]** `src/cpu/scf/rys_eri.cpp`

~~~~text
Mirrors libcint's `int2e_ip1` algorithm. The plain ERI kernel above
builds a 2D Rys grid for each primitive quartet; for the derivative
we extend that grid by one angular step on the deriv side (bra or
ket) and then read the derivative out via the nabla recurrence
   ∂/∂R_{X_d} (ab|cd) = 2·α_X · (shift_+1_d | …) - n_{X,d} · (shift_-1_d | …)
All three Cartesian axes share the same grid (only the axis-specific
cartesian stride shifts) — a direct port of CINTnabla1i_2e in libcint.
~~~~

**[344]** `src/cpu/scf/rys_eri.cpp`

~~~~text
Optimizer structure transplanted from libcint v6.2.0, commit
42ec76d6b57d8f0de8e515109c809f67e52040eb, src/optimizer.c:
CINTOpt_setij/CINTset_pairdata and gen_idx; src/cint2e.c CINT2e_loop;
src/g2e.c CINTg2e_index_xyz; src/autocode/grad2.c int2e_ip1_optimizer.
Apache-2.0, Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
Pair geometry and angular offsets are independent of the density. Keep
all primitives: this transplant introduces no new primitive screening.
~~~~

**[345]** `src/cpu/scf/rys_eri.cpp`

~~~~text
libcint v6.2.0 src/autocode/grad2.c CINTgout2e_int2e_ip1
explicitly specializes root readout for orders 1..4. Preserve the same
raise/lower expressions and summation order, making their loop bounds
immutable for the compiler; higher orders retain the dynamic kernel.
~~~~

**[346]** `src/cpu/scf/rys_roots.cpp`

~~~~text
This file is a namespaced copy of libcint's src/rys_roots.c (BSD-2,
Copyright (c) 2012 Qiming Sun). The closed-form rys_root1..5
branches, small-x/large-x polyfit dispatchers, and the public
dispatcher are retained; the short-range / STG / long-double /
quadmath variants are stripped. nroots 1..5 (d-shells, Ltot <= 8)
use the closed-form fits here; nroots 6 through 9 (f/g shells, Ltot up to
17) route to the iterative modified-Gram-Schmidt root finder in
rys_roots_iterative.{h,cpp} — libcint deliberately does NOT extend
its Chebyshev fits past nroots 5, as high-order fits degrade in the
intermediate-T regime.
~~~~

**[347]** `src/cpu/scf/rys_roots.cpp`

~~~~text
Upstream attribution:
  libcint: https://github.com/sunqm/libcint (BSD 2-clause)
  Based on PyQuante quantum chemistry program suite
  Chebyshev coefficients from Toru Shiozaki's libslater project
~~~~

**[348]** `src/cpu/scf/rys_roots.cpp`

~~~~text
── Small-x / large-x polynomial tables (copied verbatim from libcint
   src/roots_for_x0.dat, Copyright (c) 2012 Qiming Sun, BSD-2) ──────
~~~~

**[349]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
This file is a namespaced port of libcint's iterative Rys root
finder — libcint dispatches nroots 6/7 to
  segment_solve(CINTrys_jacobi, CINTrys_schmidt, breakpoint = 11):
the Jacobi-polynomial / Wheeler-recursion scheme for x <= 11, and the
modified-Gram-Schmidt scheme for x > 11. Both branches are ported.

Ported routines and their libcint origins:
  Jacobi branch (x <= 11):
    - flocke_jacobi_moments / Miller recursion ← src/rys_wheeler.c
    - wheeler_recursion                        ← src/rys_wheeler.c
    - rys_wheeler_partial                      ← src/rys_wheeler.c
    - tridiagonal eigensolver (replaces _CINTdiagonalize, which in
      libcint wraps LAPACK dstemr) — standard implicit-shift QL with
      eigenvectors (EISPACK tql2).
    - JACOBI_ALPHA / JACOBI_BETA / JACOBI_RN_PART2 / JACOBI_SN tables
                                               ← src/rys_wheeler.c
  Schmidt branch (x > 11):
    - gamma_inc_like / TURNOVER_POINT          ← src/fmt.c
    - R_dsmit (modified Gram-Schmidt)          ← src/rys_roots.c
    - _rdk_rys_roots                           ← src/rys_roots.c
    - R_dnode / _qr_step / _hessenberg_qr / _CINT_polynomial_roots
                                               ← src/find_roots.c

The closed-form rys_roots() dispatcher already strips off the
SMALLX (x <= 3e-7) and LARGEX (x >= 35+5N) regimes analytically, so
this function only ever sees the intermediate range — the
naive_jacobi_moments small-x branch of libcint is therefore not
needed and not ported.

Upstream attribution:
  libcint: https://github.com/sunqm/libcint (BSD 2-clause)
  Copyright (c) 2012 Qiming Sun.
  find_roots.c is itself modified from mpmath's
  matrices.eigen.eig (restricted to real eigenvalues).

BSD 2-Clause License — reproduced from the libcint distribution:
  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the conditions of the
  BSD 2-Clause License are met. THE SOFTWARE IS PROVIDED "AS IS".
~~~~

**[350]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
── Shared constants ─────────────────────────────────────────────────
SQRTPIE4 = sqrt(pi)/4 ... actually 0.5*sqrt(pi)/sqrt(4) — the libcint
F_0 erf-form prefactor (see fmt.c). Reproduced byte-for-byte.
~~~~

**[351]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
Recurrence coefficients of the shifted Jacobi polynomials on [0,1]
(libcint src/rys_wheeler.c). 48 entries cover all orders the
Wheeler recursion ever indexes (max index 2*nroots-2).
~~~~

**[352]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
Flocke's Miller-algorithm recipe (JCP 131, 064107) for the shifted
Jacobi moments mus[0..n-1] at parameter t (libcint
flocke_jacobi_moments, src/rys_wheeler.c). t must be > SMALLX_LIMIT —
guaranteed because rys_roots() handles the small-x regime analytically.
~~~~

**[353]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
Wheeler recursion (libcint src/rys_wheeler.c) — convert the modified
moments into the three-term recurrence coefficients (a, b) of the
orthogonal polynomials associated with the discrete Rys weight.
~~~~

**[354]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
TURNOVER_POINT[m] (libcint src/fmt.c) — T threshold below which
gamma_inc_like uses the power series and above which the erf-form.
~~~~

**[355]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
Newton/bisection root polish fallback (libcint src/find_roots.c).
~~~~

**[356]** `src/cpu/scf/rys_roots_iterative.cpp`

~~~~text
Modified Gram-Schmidt orthogonalization (libcint src/rys_roots.c).
~~~~

**[357]** `src/cpu/scf/rys_roots_iterative.h`

~~~~text
Algorithm (libcint `CINTrys_schmidt`, src/rys_roots.c, BSD-2):
  1. Compute the Boys-like "gamma incomplete" moments
       fmt_ints[m] = F_m(x),  m = 0 .. 2*nroots
     via `gamma_inc_like` — a power-series expansion for small T and
     the erf-form plus upward recurrence for large T.
  2. Build, by modified Gram-Schmidt orthogonalization over those
     moments, the coefficient matrix `cs` of the discrete orthogonal
     (Rys) polynomials up to degree nroots (`R_dsmit`).
  3. Extract the nroots roots of the degree-nroots Rys polynomial as
     the eigenvalues of its companion matrix via a Hessenberg-QR
     iteration (`_CINT_polynomial_roots` / `_hessenberg_qr`), with an
     `R_dnode` Newton/bisection polish fallback.
  4. Convert each polynomial root `r` to the libcint Rys convention
       u = r / (1 - r),
     and recover the weight from the orthonormal-polynomial sum
       w = 1 / (1/F_0 + sum_{j>=1} P_j(r)^2).
~~~~

**[358]** `src/cpu/scf/rys_roots_iterative.h`

~~~~text
Upstream attribution:
  libcint: https://github.com/sunqm/libcint (BSD 2-clause)
  Copyright (c) 2012 Qiming Sun.
  gamma_inc_like ported from libcint src/fmt.c; the Schmidt
  orthogonalization and companion-matrix root extraction from
  src/rys_roots.c and src/find_roots.c.
~~~~

## simple-dftd3

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/core/dispersion/dftd2_parameters.h` | cites | `dftd3.f` | not stated | not stated | 359 |
| `include/atomiverse/core/dispersion/dftd3_tables.h` | transcribed | not stated | not stated | not stated | 360 |
| `include/atomiverse/core/dispersion/internal/d3_zero.h` | cites | `damping/zero.f90` | 1.7.0 | not stated | 361 |
| `include/atomiverse/cpu/gpw/basis_data/dftd3_reference.h` | generated by | `src/dftd3/reference.f90`, `data/r4r2.f90`, `data/vdwrad.f90` | v1.7.0, 84cb7cddd8d6669c4ecd59b06d53e0d373656239 | LGPL-3.0-or-later, Apache-2.0 | 209 |
| `include/atomiverse/cpu/gpw/internal/dftd3.h` | transplanted | `src/dftd3/reference.f90`, `data/r4r2.f90`, `src/dftd3/model.f90`, `ncoord.f90`, `damping/rational.f90`, `disp.f90` | v1.7.0, 84cb7cddd8d6669c4ecd59b06d53e0d373656239 | LGPL-3.0-or-later, Apache-2.0 | 362, 363 |
| `src/cpu/gpw/internal/dftd3.cpp` | direct transplant | `damping/atm.f90`, `src/dftd3/model.f90`, `ncoord.f90`, `damping/rational.f90`, `zero.f90`, `disp.f90`, `src/dftd3/reference.f90`, `data/r4r2.f90` | 1.7.0, v1.7.0, 84cb7cddd8d6669c4ecd59b06d53e0d373656239 | LGPL-3.0-or-later, Apache-2.0 | 364, 365, 366, 367 |
| `src/cuda/scf/d3_zero.cu` | cites | `ncoord.f90`, `model.f90`, `damping/{zero,rational}.f90` | 1.7.0 | not stated | 368 |

**[359]** `include/atomiverse/core/dispersion/dftd2_parameters.h`

~~~~text
Source: S. Grimme, J. Comput. Chem. 27, 1787 (2006), as carried
by Quantum ESPRESSO 7.6 `Modules/mm_dispersion.f90` (`init_london`,
`vdw_coeffs`; GitHub QEF/q-e tag `qe-7.6`, file SHA-256
986dbf27cbbc57207c988e5fd5668f5823c227dd72bacd364d85420043464630). QE took
the records from the DFT-D2 section of Grimme's `dftd3.f` and converted
them with 1 J nm⁶ mol⁻¹ = 34.69 Ry Bohr⁶ and Å → Bohr, rounded to three
decimals; QE's own Z = 55–86 rows are by M. Andersson (2011). The values
below are QE's converted numbers verbatim, so a QE run is the oracle.
In-tree static data: nothing is parsed at build, test or run time.
Physics lives with the consumer (plane-wave `core/planewave/internal/d2.h`).
~~~~

**[360]** `include/atomiverse/core/dispersion/dftd3_tables.h`

~~~~text
PROVENANCE: Grimme, Antony, Ehrlich, Krieg, JCP 132, 154104 (2010);
covalent radii Pyykko & Atsumi, Chem. Eur. J. 15, 188 (2009); the rcov /
r2r4 / r0ab element tables transcribed from CP2K qs_dispersion_cnum.F
(setrcov / setr0ab). The same values are the `rcov`, `r2r4` and `r0ab`
arrays of the dftd3 reference program and of QE 7.6 `Modules/dft-d3`
(`pars.f90` / `core.f90`), the oracle of the plane-wave D3 regression.
~~~~

**[361]** `include/atomiverse/core/dispersion/internal/d3_zero.h`

~~~~text
@file core/dispersion/internal/d3_zero.h
@brief Molecular two-body terms from simple-dftd3 1.7.0 damping/zero.f90.
~~~~

**[362]** `include/atomiverse/cpu/gpw/internal/dftd3.h`

~~~~text
Transplanted from simple-dftd3 v1.7.0 @
84cb7cddd8d6669c4ecd59b06d53e0d373656239, src/dftd3/reference.f90 and
data/r4r2.f90 (LGPL-3.0-or-later); covalent radii from mctc-lib v0.7.0,
src/mctc/data/covrad.f90 (Apache-2.0). Covers Z = 1..103 with the complete
CN-resolved C6 reference set, unlike the CP2K subset in `D3Params` that the
periodic GPW / plane-wave / tight-binding consumers keep.
~~~~

**[363]** `include/atomiverse/cpu/gpw/internal/dftd3.h`

~~~~text
Transplanted from simple-dftd3 v1.7.0 @
84cb7cddd8d6669c4ecd59b06d53e0d373656239, src/dftd3/model.f90,
ncoord.f90, damping/rational.f90, disp.f90 (LGPL-3.0-or-later). The CP2K
periodic model in `dftd3_pbe` / `dftd3_pbe_bj` keeps its distinct CN and
radius conventions.
~~~~

**[364]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
simple-dftd3 1.7.0 damping/atm.f90, get_atm_dispersion_derivs.
The BJ traversal already visits each forward image within the common cutoff.
~~~~

**[365]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
Molecular algorithm: direct transplant of simple-dftd3 v1.7.0 commit
84cb7cddd8d6669c4ecd59b06d53e0d373656239, src/dftd3/model.f90
(weight_references/get_atomic_c6), ncoord.f90, damping/rational.f90 and zero.f90
(get_dispersion_derivs), disp.f90; LGPL-3.0-or-later. Reference data from
src/dftd3/reference.f90 and data/r4r2.f90; covrad from mctc-lib v0.7.0,
src/mctc/data/covrad.f90 (Apache-2.0).
mctc-lib v0.7.0 CODATA 2018 Bohr radius [Angstrom].
~~~~

**[366]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
ncoord.f90: every contribution within the independent CN cutoff survives.
~~~~

**[367]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
ncoord.f90 add_coordination_number_derivs: contract the entire CN chain.
~~~~

**[368]** `src/cuda/scf/d3_zero.cu`

~~~~text
@file cuda/scf/d3_zero.cu
@brief Directed cluster evaluation of simple-dftd3 1.7.0 molecular
ncoord.f90, model.f90 and damping/{zero,rational}.f90. See the molecular D3 pins.
~~~~

## mctc-lib

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/gpw/basis_data/dftd3_reference.h` | generated by | `src/mctc/data/covrad.f90`, `reference.f90`, `r4r2.f90`, `vdwrad.f90`, `covrad.f90` | v0.7.0 | LGPL-3.0-or-later, Apache-2.0 | 209 |
| `include/atomiverse/cpu/gpw/internal/dftd3.h` | transplanted | `src/mctc/data/covrad.f90` | v0.7.0 | LGPL-3.0-or-later, Apache-2.0 | 362 |
| `include/atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h` | cites | not stated | 0.7.0 | not stated | 369 |
| `src/cpu/gpw/internal/dftd3.cpp` | direct transplant | `src/mctc/data/covrad.f90` | v0.7.0 | LGPL-3.0-or-later, Apache-2.0 | 365 |

**[369]** `include/atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h`

~~~~text
F: tblite 0.8.0 xtb/gfn2.f90, xtb 6.8.0 param_gfn2-xtb.txt Z=9.
Electronegativity and radii: mctc-lib 0.7.0 paulingen, covrad, atomicrad.
~~~~

## dftd4 and multicharge

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/scf/internal/dftd4_tables.h` | reference | `reference.inc` | not stated | LGPL-3.0-or-later | 370 |
| `src/cpu/scf/dftd4.cpp` | follows, reference | `damping/atm.f90`, `disp.f90`, `src/dftd4/reference.inc`, `charge.f90` | v4.3.1, 4.3.1 | LGPL-3.0-or-later | 371, 372, 373, 374, 375, 376, 377, 378 |

**[370]** `include/atomiverse/cpu/scf/internal/dftd4_tables.h`

~~~~text
@file cpu/scf/internal/dftd4_tables.h
@brief In-tree DFT-D4 reference tables (Grimme/Caldeweyher D4).
Transcribed from dftd4 (LGPL-3.0-or-later) reference.inc + multicharge EEQ2019.
Nothing is parsed at build/test/run time.
~~~~

**[371]** `src/cpu/scf/dftd4.cpp`

~~~~text
Algorithm matches simple-dftd4 / multicharge (Caldeweyher et al.): EN-weighted
erf CNs, EEQ2019 charges (Ewald A-matrix when periodic), BJ-damped pair sum
over lattice images. ATM (`s9`) follows dftd4 `damping/atm.f90` with neutral
C6 reweight (dftd4 `disp.f90`).

Forces are fully analytic. Two-body: explicit BJ pair derivatives, the
CN_d4 chain through reference Gaussian weights, and an EEQ adjoint for
charge response (A λ = ∂E/∂q). ATM (`s9 ≠ 0`): explicit triple-geometry
derivatives of the damped Axilrod–Teller angle term plus the C9 → C6 →
CN_d4 chain; the neutral-charge reweight (q = 0, dftd4 `disp.f90`) is
geometry-independent, so the ATM leg needs no EEQ adjoint.
~~~~

**[372]** `src/cpu/scf/dftd4.cpp`

~~~~text
dftd4 v4.3.1 src/dftd4/reference.inc (LGPL-3.0-or-later), refq and refh
in reference-system order. xtb v6.8.0 newD4Model selects both together.
~~~~

**[373]** `src/cpu/scf/dftd4.cpp`

~~~~text
dftd4 4.3.1 src/dftd4/reference.inc, refq/refh for F and HF.
~~~~

**[374]** `src/cpu/scf/dftd4.cpp`

~~~~text
EEQ CN uses fixed 25 Bohr cutoff (dftd4 charge.f90).
~~~~

**[375]** `src/cpu/scf/dftd4.cpp`

~~~~text
dftd4 damping/atm.f90 triple_scale — distribute image-self triples.
~~~~

**[376]** `src/cpu/scf/dftd4.cpp`

~~~~text
C6 matrix must be the **neutral-charge** reweight (q=0), matching
simple-dftd4 `disp.f90`. Zero-damping alp=16 with BJ critical radii.
~~~~

**[377]** `src/cpu/scf/dftd4.cpp`

~~~~text
ATM three-body: reweight C6 at q = 0 (dftd4 disp.f90).
~~~~

**[378]** `src/cpu/scf/dftd4.cpp`

~~~~text
Neutral-charge reweight (dftd4 disp.f90): ζ at q = 0 is a constant
per (Z, reference), so gw0 = gwk·ζ0 moves only through CN_d4.
~~~~

## tblite

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h` | transcribed | `src/tblite/xtb/gfn1.f90`, `gfn1.f90` | not stated | LGPL-3.0-or-later | 379, 380 |
| `include/atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h` | transcribed | not stated | 0.8.0 | not stated | 369, 381, 382 |
| `include/atomiverse/cpu/semiempirical/basis_data/ipea_tables.h` | transcribed | `src/tblite/xtb/ipea1.f90`, `ipea1.f90` | not stated | LGPL-3.0-or-later | 383, 384 |
| `src/cpu/semiempirical/gfn1_basis.h` | cites | `basis/slater.f90` | not stated | not stated | 385 |
| `src/cpu/semiempirical/gfn2.cpp` | cites | `basis/slater.f90` | not stated | not stated | 386 |
| `src/cpu/semiempirical/ipea.cpp` | cites | `basis/slater.f90` | not stated | not stated | 385 |

**[379]** `include/atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h`

~~~~text
Transcribed from tblite `src/tblite/xtb/gfn1.f90` (LGPL-3.0-or-later),
which is bit-identical to xtb `param_gfn1-xtb.txt` (Grimme, Bannwarth,
Shushkov, JCTC 2017, DOI 10.1021/acs.jctc.7b00118). No runtime parser.
~~~~

**[380]** `include/atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h`

~~~~text
@brief Global GFN1 Hamiltonian / D3 / repulsion numbers (tblite gfn1.f90).
~~~~

**[381]** `include/atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h`

~~~~text
@file cpu/semiempirical/basis_data/gfn2_xtb_tables.h
@brief Static GFN2-xTB element parameters (H/C/N/O/F). Transcribed from
       param_gfn2-xtb.txt / tblite xtb/gfn2.f90 (Bannwarth 2019).
~~~~

**[382]** `include/atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h`

~~~~text
@brief Global GFN2 Hamiltonian scales (tblite / param_gfn2-xtb.txt).
~~~~

**[383]** `include/atomiverse/cpu/semiempirical/basis_data/ipea_tables.h`

~~~~text
Transcribed from tblite `src/tblite/xtb/ipea1.f90` (LGPL-3.0-or-later),
which is bit-identical to xtb `param_ipea-xtb.txt` (Ásgeirsson, Bauer,
Grimme, Chem. Sci. 2017, DOI 10.1039/c7sc00601b). No runtime parser.
~~~~

**[384]** `include/atomiverse/cpu/semiempirical/basis_data/ipea_tables.h`

~~~~text
@brief Global IPEA Hamiltonian / D3 / repulsion numbers (tblite ipea1.f90).
~~~~

**[385]** `src/cpu/semiempirical/gfn1_basis.h`, `src/cpu/semiempirical/ipea.cpp`

~~~~text
Stewart STO-nG (JCP 52, 431 (1970)) as used by tblite basis/slater.f90.
~~~~

**[386]** `src/cpu/semiempirical/gfn2.cpp`

~~~~text
Stewart STO-nG (tblite basis/slater.f90). 1s n=3; 2s/2p n=4.
~~~~

## xtb

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h` | transcribed | `gfn0_param.f90` | xtb 6.7 | not stated | 387, 388 |
| `include/atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h` | transcribed | `param_gfn1-xtb.txt` | 7b00118 | LGPL-3.0-or-later | 379 |
| `include/atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h` | transcribed | `param_gfn2-xtb.txt`, `xtb/gfn2.f90` | xtb 6.8 | not stated | 369, 381, 382 |
| `include/atomiverse/cpu/semiempirical/basis_data/ipea_tables.h` | transcribed | `param_ipea-xtb.txt`, `src/param/atomicrad.f90` | xtb 6.8 | LGPL-3.0-or-later | 383, 389 |
| `include/atomiverse/cpu/semiempirical/internal/ipea_cubic.h` | cites | `thirdorder.f90` | not stated | not stated | 390 |
| `src/cpu/scf/dftd4.cpp` | reference | not stated | v6.8.0 | LGPL-3.0-or-later | 372 |
| `src/cpu/semiempirical/ipea.cpp` | cites | `scf_module.F90`, `disp/cutoff.f90` | xtb 6.8 | not stated | 391, 392 |

**[387]** `include/atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h`

~~~~text
@file cpu/semiempirical/basis_data/gfn0_tables.h
@brief Static GFN0-xTB H/C/N/O rows transcribed from xtb/pprcht gfn0_param.
~~~~

**[388]** `include/atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h`

~~~~text
Transcribed from pprcht/gfn0 `gfn0_param.f90` (xtb 6.7.1 GFN0).
~~~~

**[389]** `include/atomiverse/cpu/semiempirical/basis_data/ipea_tables.h`

~~~~text
xtb 6.8.0 src/param/atomicrad.f90, distinct from D3 CN.
~~~~

**[390]** `include/atomiverse/cpu/semiempirical/internal/ipea_cubic.h`

~~~~text
xtb thirdorder.f90 uses atomic charge, the negative of our excess population.
The derivative with respect to each constituent shell is the same.
~~~~

**[391]** `src/cpu/semiempirical/ipea.cpp`

~~~~text
xtb scf_module.F90 intcut at accuracy <= 1. Use the same primitive
pairs for the overlap and its derivative.
~~~~

**[392]** `src/cpu/semiempirical/ipea.cpp`

~~~~text
xtb 6.8.0 disp/cutoff.f90 smooth_cutoff. The shared workspace takes
a hard cutoff. Leave only the switching interval to this contraction,
using its normalized C6 weights and their CN derivatives.
~~~~

## CP2K

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/core/dispersion/dftd3_tables.h` | transcribed | `qs_dispersion_cnum.F` | not stated | not stated | 360, 393 |
| `include/atomiverse/cpu/electronic/aspc_predictor.h` | cites | `qs_wf_history_methods.F` | not stated | not stated | 394 |
| `include/atomiverse/cpu/gpw/basis_data/gpw_tables.h` | cites | not stated | not stated | GPL-2.0-or-later | 395, 396, 397 |
| `include/atomiverse/cpu/gpw/gaussian_basis.h` | cites | not stated | not stated | not stated | 398 |
| `include/atomiverse/cpu/gpw/internal/dft_plus_u.h` | cites | `dft_plus_u.F` | not stated | not stated | 399, 400, 401 |
| `include/atomiverse/cpu/gpw/internal/dftd3.h` | transplanted | not stated | not stated | LGPL-3.0-or-later, Apache-2.0 | 362, 363, 402 |
| `include/atomiverse/cpu/gpw/internal/gpw_atom.h` | cites | not stated | not stated | not stated | 403 |
| `include/atomiverse/cpu/gpw/internal/ot.h` | reference | `preconditioner_makes.F` | not stated | not stated | 404 |
| `include/atomiverse/cpu/gpw/internal/product_collint.h` | after | not stated | not stated | BSD-3-Clause | 405 |
| `include/atomiverse/cpu/gpw/internal/rvv10.h` | cites | `rVV10_kernel_table.dat` | not stated | not stated | 406 |
| `include/atomiverse/cpu/gpw/internal/rvv10_kernel_data.h` | cites | `rVV10_kernel_table.dat` | not stated | not stated | 407 |
| `include/atomiverse/cpu/xc/internal/pade.h` | ported | `src/xc/xc_pade.F` | not stated | not stated | 408 |
| `include/atomiverse/cuda/xc/xc_pade.cuh` | mirror | not stated | not stated | not stated | 409 |
| `include/atomiverse/electronic/gpw_pbe_spin_density.h` | follow | `xc_libxc.F` | not stated | not stated | 410 |
| `src/core/dispersion/dftd3_parameters.cpp` | cites | `qs_dispersion_pairpot.F` | not stated | not stated | 411 |
| `src/cpu/electronic/aspc_predictor.cpp` | reference | `qs_wf_history_methods.F` | not stated | not stated | 412 |
| `src/cpu/gpw/internal/collocate.cpp` | cites | `src/pw/fft/fftsg_lib.F` | c92cc08 | GPL-2.0-or-later | 413 |
| `src/cpu/gpw/internal/dftd3.cpp` | direct transcription | `qs_dispersion_utils.F`, `pairpot.F`, `qs_dispersion_d3.F` | not stated | not stated | 414, 415, 416 |
| `src/cpu/gpw/internal/gpw_forces.cpp` | cites | `dft_plus_u.F` | not stated | not stated | 417 |
| `src/cpu/gpw/internal/kpoints.cpp` | cites | `qs_interactions.F` | not stated | not stated | 418 |
| `src/cpu/gpw/internal/mt_poisson.cpp` | adapted from | `src/pw/mt_util.F`, `pw_poisson_types.F` | v2026.2, 148c8f3b92ba5ec469c2d31e72572343cc8b517c | GPL-2.0-or-later, GPL-2.0-only | 419 |
| `src/cpu/gpw/internal/ot.cpp` | cites | `preconditioner_makes.F`, `qs_ot_minimizer.F` | not stated | not stated | 420, 421 |
| `src/cpu/gpw/internal/periodic_d2.cpp` | cites | `qs_dispersion_d2.F` | v2026.2 | not stated | 422 |
| `src/cpu/gpw/internal/product_collint.cpp` | near-literal port | `aobasis/ao_util.F` | not stated | BSD-3-Clause | 423, 424 |
| `src/cpu/gpw/internal/rvv10.cpp` | follow | `qs_dispersion_nonloc.F` | not stated | not stated | 425 |
| `src/cpu/gpw/internal/rvv10_kernel_data.cpp` | transcribed | `rVV10_kernel_table.dat` | not stated | not stated | 426 |
| `src/cpu/gpw/internal/vdw_df.cpp` | follow | `qs_dispersion_nonloc.F` | not stated | not stated | 427 |
| `src/cpu/xc/pade.cpp` | direct port | `src/xc/xc_pade.F`, `xc_functionals_utilities.F`, `xc_pade.F` | not stated | not stated | 428, 429, 430, 431 |
| `src/cuda/xc/xc_pade.cu` | cites | `xc_pade.F` | not stated | not stated | 432 |

**[393]** `include/atomiverse/core/dispersion/dftd3_tables.h`

~~~~text
AUTO-GENERATED from CP2K qs_dispersion_cnum.F (setrcov/setr0ab). 103 elems.
~~~~

**[394]** `include/atomiverse/cpu/electronic/aspc_predictor.h`

~~~~text
B_j = (-1)^(j+1) · j · C(2n, n−j) / C(2n−2, n−1),  j = 1 (newest) … n,
with n = `n_vectors` = k+2 for ASPC order k (Kolafa, J. Comput. Chem. 25,
335 (2004); the same expression as CP2K qs_wf_history_methods.F,
`wfi_aspc_nr`). The weights sum to 1 and reproduce a linear trend exactly;
they are deliberately *not* Lagrange extrapolation weights, which are
unstable in a self-consistent predictor-corrector loop.
@param n_vectors Number of snapshots, ≥ 1 (1 gives the plain warm start).
@return B_1 … B_n, newest snapshot first (dimensionless).
@throws std::invalid_argument when n_vectors < 1;
        std::overflow_error when the binomials exceed 64 bits.
~~~~

**[395]** `include/atomiverse/cpu/gpw/basis_data/gpw_tables.h`

~~~~text
GENERATED ONCE by tools/gen_gpw_tables.cpp from the published parameter
sets and committed as plain C++ data — nothing is parsed at build or run
time. Provenance: GTH-PBE — Krack, TCA 114, 145 (2005); GTH-PADE —
Goedecker-Teter-Hutter, PRB 54, 1703 (1996) / Hartwigsen et al., PRB 58,
3641 (1998); MOLOPT bases — VandeVondele & Hutter, JCP 127, 114105 (2007);
GTH-PADE bases — the CP2K BASIS_SET distribution of the same papers.
Consumed by the GthPotential / GaussianBasis lookup constructors only.
~~~~

**[396]** `include/atomiverse/cpu/gpw/basis_data/gpw_tables.h`

~~~~text
── Ni / O PADE (DFT+U NiO foothold: SZV-GTH-PADE + GTH-PADE) ─────────────
Provenance: CP2K GTH_POTENTIALS / BASIS_SET (Krack 2005; GTH-PADE).
~~~~

**[397]** `include/atomiverse/cpu/gpw/basis_data/gpw_tables.h`

~~~~text
CP2K BASIS_MOLOPT and GTH_POTENTIALS (GPL-2.0-or-later), Al q3.
~~~~

**[398]** `include/atomiverse/cpu/gpw/gaussian_basis.h`

~~~~text
Provenance: MOLOPT — VandeVondele & Hutter, JCP 127, 114105 (2007);
GTH-PADE bases — the CP2K BASIS_SET distribution. Throws
std::runtime_error naming the supported entries when (element, name) is
not in the table — no fallback.
@param element Chemical element (e.g. `molrs::Element::O`).
@param name    Basis name (e.g. "DZVP-MOLOPT-SR-GTH").
~~~~

**[399]** `include/atomiverse/cpu/gpw/internal/dft_plus_u.h`

~~~~text
Occupation matrix on the AO subspace of atom A with angular momentum L:
  \( n_{mm'} = \tfrac12\big[(PS)_{mm'} + (SP)_{mm'}\big] \)  (Mulliken, symmetrized).
Energy (one spin channel, U in Hartree):
  \( E_U = \tfrac12 U\big[\mathrm{Tr}\,n - \mathrm{Tr}(n n)\big] \).
Subspace potential \( V_{mm'} = U(\tfrac12\delta_{mm'} - n_{mm'}) \),
scattered to the full AO matrix \(\hat V\). What enters the Fock matrix is
the **variational** derivative for this occupation,
  \( \partial E_U/\partial P = \tfrac12(\hat V S + S\hat V) \)
— adding bare \(\hat V\) instead leaves the SCF fixed point non-stationary
for the reported \(E_U[n(P,S)]\), which broke the analytic-vs-FD force
dual gate by O(1) Ha/Bohr on the H₂ DZV +U toy (2026-07-31). CP2K applies
the same S-weighted form for its geometry-dependent Mulliken-charges
method (`dft_plus_u.F`: `h_block += ½(dEdq_i+dEdq_j)·S_ij`).
~~~~

**[400]** `include/atomiverse/cpu/gpw/internal/dft_plus_u.h`

~~~~text
CP2K dft_plus_u.F::mulliken, Γ UKS (spin factor one).
Cache only selected same-atom overlap blocks for this geometry.
~~~~

**[401]** `include/atomiverse/cpu/gpw/internal/dft_plus_u.h`

~~~~text
The Mulliken occupation \(n=\tfrac12[(PS)+(SP)]\) depends on geometry
through \(S\), so at fixed \(P\) the +U energy contributes
\(dE_U/dR=\mathrm{Tr}[M\,dS]\) with \(M=\tfrac12(\hat V P+P\hat V)\) and
\(\hat V\) the Dudarev potential scattered on the full AO matrix. The
standard \(W\!\cdot\!dS\) Pulay contraction then picks it up as
\(W\leftarrow W-M\) — the same device CP2K uses for its
geometry-dependent Mulliken-charges +U (`dft_plus_u.F`, `matrix_w`
correction).
~~~~

**[402]** `include/atomiverse/cpu/gpw/internal/dftd3.h`

~~~~text
A self-contained additive correction (energy + analytic forces) on top of
the GPW DFT, evaluated as a pairwise sum over the (periodically imaged)
atoms. Method: Grimme, Antony, Ehrlich, Krieg, J. Chem. Phys. 132, 154104
(2010), zero damping; bit-for-bit faithful to CP2K's `qs_dispersion_d3`:
~~~~

**[403]** `include/atomiverse/cpu/gpw/internal/gpw_atom.h`

~~~~text
Converts each contracted shell of `basis` into Cartesian
GridBasisFunctions centered at `pos`, folding the per-primitive Gaussian
normalization N(alpha,L) = (2 alpha/pi)^{3/4} (4 alpha)^{L/2} into the
coefficient (the L alpha-power is what fixes the spanned space to match
CP2K; the constant factor is irrelevant to the energy). Angular
functions are the (2L+1) pure-spherical real solid harmonics from
real_solid_harmonics(L), for any L.
@param pos   Atom position [Bohr]; z_val is taken from `pot.zion`.
@param basis Contracted Gaussian basis to center at `pos`.
@param pot   GTH pseudopotential (local + nonlocal channels).
@param z     Atomic number Z (needed only for DFT-D3, GpwDft.d3).
~~~~

**[404]** `include/atomiverse/cpu/gpw/internal/ot.h`

~~~~text
References:
  - VandeVondele & Hutter, J. Chem. Phys. 118, 4365 (2003)
  - Kühne et al., J. Chem. Phys. 152, 194103 (2020) §VII C
  - CP2K `qs_ot*.F` / `preconditioner_makes.F` (FULL_SINGLE_INVERSE)
~~~~

**[405]** `include/atomiverse/cpu/gpw/internal/product_collint.h`

~~~~text
Algorithm after CP2K `src/grid/cpu/grid_cpu_collint.h` (BSD-3-Clause,
Ole Schuett et al.): expand (r−ra)^{la}(r−rb)^{lb} into powers of (r−rp),
form cxyz, precompute pol[dir][l][i] = (r−rp)^l exp(−p(r−rp)²) with exp
recurrence, contract cxyz→grid (collocate) or the transpose (integrate).
~~~~

**[406]** `include/atomiverse/cpu/gpw/internal/rvv10.h`

~~~~text
Revised VV10 (Sabatini, Gorni, de Gironcoli, Phys. Rev. B **87**, 041108(R)
(2013)) evaluated with the Román–Pérez–Soler FFT method, matching CP2K
`VDW_POTENTIAL NON_LOCAL TYPE RVV10` (kernel table `rVV10_kernel_table.dat`,
default b = 6.3, C = 0.0093).
~~~~

**[407]** `include/atomiverse/cpu/gpw/internal/rvv10_kernel_data.h`

~~~~text
@file cpu/gpw/internal/rvv10_kernel_data.h
@brief Accessors for rVV10 RPS kernel tables (CP2K rVV10_kernel_table.dat).
~~~~

**[408]** `include/atomiverse/cpu/xc/internal/pade.h`

~~~~text
This is CP2K's *native* PADE functional (CP2K evaluates it in
`src/xc/xc_pade.F`, NOT through libxc). It is the LDA used together with the
GTH-PADE pseudopotentials, and is exactly the functional driving the first
GPW parity targets `tests/QS/regtest-gpw-1/Ar.inp` and `H2.inp`. Ported here
so the native XC library (spec `native-xc-libxc-parity`, item X2) can
reproduce CP2K's PADE energy/potential.
~~~~

**[409]** `include/atomiverse/cuda/xc/xc_pade.cuh`

~~~~text
Thin CUDA foothold mirroring `cpu::gpw::xc_grid_pade` /
`evaluate_xc(XCType::PADE)`
(CP2K-native PADE, not libxc). Per-point arithmetic is transcribed from
`src/cpu/xc/pade.cpp` so device results match the CPU oracle to ~1e-12.
Not a full GPW SCF product: density collocation, KS integrate, and the
outer Driver loop stay on CPU.
~~~~

**[410]** `include/atomiverse/electronic/gpw_pbe_spin_density.h`

~~~~text
@brief Prepare collinear GPW PBE densities for a point evaluation, following
CP2K 2026.2 xc_libxc.F (libxc_lsd_calc) and the XC density cutoff.
@param alpha Alpha spin density [Bohr^-3], replaced by its functional input.
@param beta Beta spin density [Bohr^-3], replaced by its functional input.
~~~~

**[411]** `src/core/dispersion/dftd3_parameters.cpp`

~~~~text
D3 coordination-number prefactor k2 (CP2K qs_dispersion_pairpot.F).
~~~~

**[412]** `src/cpu/electronic/aspc_predictor.cpp`

~~~~text
Reference: Kolafa, J. Comput. Chem. 25, 335 (2004); CP2K
           qs_wf_history_methods.F (wfi_aspc_nr)
~~~~

**[413]** `src/cpu/gpw/internal/collocate.cpp`

~~~~text
Default FFTSG lengths from CP2K c92cc08, src/pw/fft/fftsg_lib.F.
Copyright 2000-2026 CP2K developers group. SPDX-License-Identifier: GPL-2.0-or-later
~~~~

**[414]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
A direct transcription of CP2K's qs_dispersion_d3 / qs_dispersion_cnum for a
single (Γ-point, orthorhombic) cell: coordination numbers and the two-body
C6/C8 dispersion are summed over lattice images out to `rcut`, and the
analytic forces include both the explicit R-dependence of the damped
1/R^n terms and the implicit dependence through the coordination numbers
(the dC6/dCN chain). Energies are in Hartree, forces in Hartree/Bohr.
~~~~

**[415]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
--- PBE zero-damping parameters (CP2K qs_dispersion_utils.F / pairpot.F) ---
~~~~

**[416]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
CP2K-style enumeration over AB then C in cell_c: the AB pairs replicate
the half neighbor list sab_vdw exactly as the two-body loop does —
iatom <= jatom with ONE orientation per image for i < j, and both +T/-T
images for the self-pair i == j (compensated by fac = 0.5 below, CP2K
qs_dispersion_d3.F). Enumerating off-home i != j pairs in both
orientations instead counts every CASE 3 triple class twice (6 anchored
representatives x fac0 = 1/3): on the periodic 6 A water-dimer twin
that inflated the ATM energy from +7.85e-7 to +6.25e-6 Ha — caught by
the regressions/gpw/d3 CP2K pin.
~~~~

**[417]** `src/cpu/gpw/internal/gpw_forces.cpp`

~~~~text
── Dudarev DFT+U geometric term ───────────────────────────────────────
n = ½(PS+SP)|shell depends on geometry through S, so at fixed P the +U
energy adds dE_U/dR = Tr[M dS] with M = ½(V̂P+PV̂) per spin. Folding
W ← W − M lets the existing W·dS Pulay term carry it (CP2K
dft_plus_u.F matrix_w correction shape). Uses the same image-summed
overlaps as the Pulay loop, so the derivative matches the SCF's S.
~~~~

**[418]** `src/cpu/gpw/internal/kpoints.cpp`

~~~~text
CP2K qs_interactions.F init_interaction_radii_orb_basis takes
the outermost shell radius per primitive, EPS_PGF_ORB = sqrt(EPS_DEFAULT).
~~~~

**[419]** `src/cpu/gpw/internal/mt_poisson.cpp`

~~~~text
Adapted from CP2K v2026.2 src/pw/mt_util.F (blob
148c8f3b92ba5ec469c2d31e72572343cc8b517c) and pw_poisson_types.F.
Copyright 2000-2026 CP2K developers group <https://cp2k.org>.
CP2K source license: GPL-2.0-or-later; this project uses GPL-2.0-only.
Martyna & Tuckerman, J. Chem. Phys. 110, 2810 (1999).
~~~~

**[420]** `src/cpu/gpw/internal/ot.cpp`

~~~~text
CP2K make_full_single_inverse (preconditioner_makes.F):
  M = H
  cThc ← Cᵀ H C;  ε_HOMO = max eig(cThc)
  cThc ← cThc − ½ I
  M  ← M − 2 (S C) cThc (S C)ᵀ
  ε_min ← min generalized eig of (M, S)   (dense dsygvd; CP2K uses Arnoldi)
  σ  ← max(1.5 (ε_min − ε_HOMO), energy_gap)
  if ε_min < σ: M ← M + (σ − ε_min) S
Dense inverse via symmetric eigendecomposition (PSD guard).
~~~~

**[421]** `src/cpu/gpw/internal/ot.cpp`

~~~~text
DIIS B matrix uses CP2K's default g·e metric (qs_ot_minimizer.F):
  when adding history index j, B_ij = −s ⟨g_j, e_i⟩ for i ≤ j, then
  B_ji = B_ij. The e·e Pulay form is available in CP2K but is the slower
  of the two options there; product path matches the default.
~~~~

**[422]** `src/cpu/gpw/internal/periodic_d2.cpp`

~~~~text
@file cpu/gpw/internal/periodic_d2.cpp
@brief CP2K v2026.2 qs_dispersion_d2.F, calculate_dispersion_d2_pairpot.
~~~~

**[423]** `src/cpu/gpw/internal/product_collint.cpp`

~~~~text
Near-literal port of CP2K `src/grid/cpu/grid_cpu_collint.h` ortho path
(BSD-3-Clause, Ole Schuett et al.) plus:
  - process-wide sphere-bounds cache (keyed by dh + discretized radius)
  - lp_z-specialized inner contract (CP2K GRID_MAX_LP_OPTIMIZED=9)
  - portable xsimd on contiguous z-runs with 4-wide residual (AVX-512 hosts)
  - integrate residual: short-segment scalar (skip batch zero+reduce),
    zero-pol skip on reverse, Ltot triangular skip on rectangular monom walks,
    cab shared-alpha from n≥4
~~~~

**[424]** `src/cpu/gpw/internal/product_collint.cpp`

~~~~text
CP2K 2026.2 aobasis/ao_util.F, exp_radius and exp_radius_very_extended.
Search only the decreasing side. Starting at zero loses diffuse
angular terms whose prefactor is small but whose maximum exceeds eps.
~~~~

**[425]** `src/cpu/gpw/internal/rvv10.cpp`

~~~~text
Energy + self-consistent potential follow CP2K `qs_dispersion_nonloc.F`
(`get_q0_on_grid_rvv10`, `vdW_energy`, `get_potential`).
~~~~

**[426]** `src/cpu/gpw/internal/rvv10_kernel_data.cpp`

~~~~text
@file cpu/gpw/internal/rvv10_kernel_data.cpp
@brief rVV10 RPS kernel tables from CP2K rVV10_kernel_table.dat (float32 zlib).

PROVENANCE: Sabatini, Gorni, de Gironcoli, Phys. Rev. B 87, 041108(R) (2013);
CP2K data file `rVV10_kernel_table.dat` (nqs=20, nr=1024, r_max=100 Bohr).
Transcribed offline; no runtime file I/O. Float32 keeps energy-safe truncation.
d²φ/dk² omitted — evaluation uses linear k-interpolation (DRSLL path).
~~~~

**[427]** `src/cpu/gpw/internal/vdw_df.cpp`

~~~~text
Energy + self-consistent potential follow Soler et al. and CP2K
`qs_dispersion_nonloc.F` (`get_q0_on_grid_vdw`, `vdW_energy`, `get_potential`).
~~~~

**[428]** `src/cpu/xc/pade.cpp`

~~~~text
Direct port of CP2K `src/xc/xc_pade.F` routines `pade_lsd_0` (energy) and
`pade_lsd_1` (potential), with the spin-interpolation function `f(x)` and
its first derivative from `calc_fx_*` in `xc_functionals_utilities.F`.
~~~~

**[429]** `src/cpu/xc/pade.cpp`

~~~~text
Padé coefficients (paramagnetic set), CP2K xc_pade.F lines 47-54.
~~~~

**[430]** `src/cpu/xc/pade.cpp`

~~~~text
Spin-interpolation increments (ferro - para), CP2K xc_pade.F lines 56-63.
~~~~

**[431]** `src/cpu/xc/pade.cpp`

~~~~text
@brief Spin-interpolation function f(x) and its derivative df/dx.
f(x) = ((1+x)^(4/3) + (1-x)^(4/3) - 2) / (2^(4/3) - 2),
with the |x| >= 1 limits taken from CP2K calc_fx (one spin density -> 0).
~~~~

**[432]** `src/cuda/xc/xc_pade.cu`

~~~~text
── Padé coefficients (verbatim from pade.cpp / CP2K xc_pade.F) ──────────
Paramagnetic set.
~~~~

## Quantum ESPRESSO

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/core/dispersion/dftd2_parameters.h` | cites | `Modules/mm_dispersion.f90` | qe-7.6 | not stated | 359 |
| `include/atomiverse/core/dispersion/dftd3_tables.h` | transcribed, reference | `pars.f90`, `core.f90`, `Modules/dft-d3/pars.f90` | QE 7.6 | not stated | 360, 433 |
| `include/atomiverse/core/planewave/dispersion.h` | cites | `Modules/read_namelists.f90`, `Modules/mm_dispersion.f90`, `Modules/tsvdw.f90` | QE 7.6 | not stated | 434, 435, 436 |
| `include/atomiverse/core/planewave/internal/d2.h` | as in | `Modules/mm_dispersion.f90` | QE 7.6 | not stated | 437 |
| `include/atomiverse/core/planewave/internal/d3.h` | reference | `Modules/dft-d3/core.f90` | QE 7.6 | not stated | 438 |
| `include/atomiverse/core/planewave/internal/ts.h` | cites | `Modules/tsvdw.f90` | not stated | not stated | 439 |
| `include/atomiverse/cpu/gpw/internal/xdm_dispersion.h` | cites | `PW/src/xdm_dispersion.f90` | not stated | not stated | 440 |
| `include/atomiverse/cpu/planewave/internal/convergence.h` | follow | `PW/src/electrons.f90`, `PW/src/c_bands.f90` | not stated | not stated | 441, 442 |
| `include/atomiverse/cpu/planewave/internal/core_correction.h` | cites | `upflib/rhoc_mod.f90`, `PW/src/set_rhoc.f90`, `PW/src/force_cc.f90`, `PW/src/stres_cc.f90` | QE 7.6 | not stated | 443, 444 |
| `include/atomiverse/cpu/planewave/internal/nc_potential.h` | cites | `Modules/read_pseudo.f90`, `upflib/vloc_mod.f90`, `upflib/rhoc_mod.f90` | QE 7.6 | not stated | 445 |
| `include/atomiverse/cpu/planewave/internal/periodic_d2.h` | cites | `mm_dispersion.f90` | QE 7.6 | not stated | 446 |
| `include/atomiverse/cpu/planewave/internal/projector_harmonics.h` | cites | `Modules/ylmr2.f90`, `upflib/init_us_2_acc.f90` | QE 7.6 | not stated | 447 |
| `include/atomiverse/cpu/planewave/internal/pw_forces.h` | cites | `PW/src/force_us.f90` | not stated | not stated | 448 |
| `include/atomiverse/cpu/planewave/internal/pw_radial_derivatives.h` | cites | `upflib/vloc_mod.f90` | QE 7.6 | not stated | 449, 450 |
| `include/atomiverse/cpu/planewave/internal/pw_setup.h` | cites | `vloc_mod.f90` | not stated | not stated | 451 |
| `include/atomiverse/cpu/planewave/internal/mp1_fill.h` (was `include/atomiverse/cpu/planewave/internal/qe_mp1.h`) | after | `Modules/{wgauss,w1gauss}.f90` | QE 7.6 | not stated | 452 |
| `include/atomiverse/cpu/planewave/internal/signed_spin_gga.h` (was `include/atomiverse/cpu/planewave/internal/qe_spin_gga.h`) | from libxc | `XClib/qe_funct_corr_lda_lsda.f90`, `XClib/qe_funct_corr_gga.f90` | QE 7.6 | not stated | 453, 454 |
| `include/atomiverse/cpu/planewave/internal/radial_table.h` | cites | `upflib/uspp_data.f90`, `upflib/beta_mod.f90`, `upflib/vloc_mod.f90` | QE 7.6 | not stated | 455, 456 |
| `include/atomiverse/electronic/pbe_parameters.h` | cites | `XClib/qe_funct_exch_gga.f90` | QE 7.6 | not stated | 457 |
| `include/atomiverse/electronic/pz81.h` | as in | `XClib/qe_funct_corr_lda_lsda.f90` | QE 7.6 | not stated | 458 |
| `src/cpu/electronic/smearing.cpp` | cites | `Modules/wgauss.f90`, `Modules/w1gauss.f90`, `PW/src/efermig.f90` | QE 7.6 | not stated | 459, 460 |
| `src/cpu/gpw/internal/vdw_df_kernel_data.cpp` | transcribed | not stated | 0.5.0 | not stated | 461 |
| `src/cpu/planewave/internal/davidson.cpp` | cites | `PW/src/g_psi.f90` | not stated | not stated | 462 |
| `src/cpu/planewave/internal/ewald.cpp` | cites | `PW/src/ewald.f90` | QE 7.5, 770a0b2d12928a67048e2f3da8d10d057e52179e | GPL (version not stated) | 463 |
| `src/cpu/planewave/internal/nc_potential.cpp` | ported from | `upflib/simpsn.f90` | qe-7.5, 770a0b2d12928a67048e2f3da8d10d057e52179e, a9cfb5b33810860f53abbc30a85cb9a8a8618434 | GPL (version not stated) | 464 |
| `src/cpu/planewave/internal/pw_setup.cpp` | cites | `atwfc_mod.f90`, `vloc_mod.f90`, `upflib/gth.f90` | QE 7.6 | not stated | 465, 466, 467 |
| `src/cpu/planewave/internal/pw_subspace.cpp` | cites | `atomic_wfc_mod.f90` | not stated | not stated | 468 |
| `src/cpu/planewave/internal/ts_dispersion.cpp` | follow | `Modules/tsvdw.f90` | not stated | not stated | 469 |
| `src/cpu/planewave/pw_solver.cpp` | cites | `PW/src/forces.f90` | not stated | not stated | 470 |

**[433]** `include/atomiverse/core/dispersion/dftd3_tables.h`

~~~~text
PROVENANCE: the tabulated C6 references of Grimme, Antony, Ehrlich, Krieg,
J. Chem. Phys. 132, 154104 (2010), transcribed once from the published D3
reference table (c6, iat, jat, cn_a, cn_b). Each packed index is
Z + 1000*(ref-1), decoded by `D3Params` (`decode_index`); records whose
decoded Z exceeds `kMaxElem` (padding rows) are not used. 171 records --
the pairs over the supported elements, out of the 57291 that cover
Z = 1..94. Elements outside the set THROW (no fallback): see
`D3Params::supports_element`. The H and O rows equal QE 7.6
`Modules/dft-d3/pars.f90` (checked by the plane-wave D3 regression).
~~~~

**[434]** `include/atomiverse/core/planewave/dispersion.h`

~~~~text
@brief QE's default `london_rcut` [Bohr] (`Modules/read_namelists.f90`).
~~~~

**[435]** `include/atomiverse/core/planewave/dispersion.h`

~~~~text
S. Grimme, J. Comput. Chem. 27, 1787 (2006). Pair energy
E_ij = −s6 C6_ij f(r)/r⁶ with C6_ij = √(C6_i C6_j) and the Fermi damping
f = 1/(1 + exp(−20 (r/(R0_i + R0_j) − 1))), summed over every pair and
periodic image within `cutoff_bohr` as QE 7.6 `Modules/mm_dispersion.f90`
(`energy_london`, `force_london`, `stres_london`) does. Atomic C6 and R0
come from `dispersion::kD2Elements` unless `elements` replaces them. D2
does not depend on the functional: `scale` is the functional's s6.
~~~~

**[436]** `include/atomiverse/core/planewave/dispersion.h`

~~~~text
@brief Periodic self-consistent Tkatchenko–Scheffler dispersion for
restricted PBE at Gamma with Fermi–Dirac occupations and UPF atomic
densities (Z = 1..18). See QE 7.6 Modules/tsvdw.f90.
~~~~

**[437]** `include/atomiverse/core/planewave/internal/d2.h`

~~~~text
The oracle is QE 7.6 `Modules/mm_dispersion.f90` (`energy_london`,
`force_london`, `stres_london`); method of S. Grimme, J. Comput. Chem. 27,
1787 (2006). Parameters come from `core/dispersion/dftd2_parameters.h`,
condensed per species pair into `D2Pair`. Lengths are Bohr, energies
Hartree; the derivative is taken with respect to the *squared* distance,
as in `d3.h`.
~~~~

**[438]** `include/atomiverse/core/planewave/internal/d3.h`

~~~~text
The oracle is QE 7.6 `Modules/dft-d3/core.f90` (`pbcncoord`, `getc6`,
`get_dC6_dCNij`, `pbcedisp`, `pbcthreebody`, `pbcgdisp`); method of
Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010) and
Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32, 1456 (2011). Reference
data come from the shared tables (`core/dispersion/dftd3_parameters.h`),
condensed per species pair into `D3Pair`. Lengths are Bohr, energies
Hartree. Every derivative is taken with respect to a *squared* distance.
~~~~

**[439]** `include/atomiverse/core/planewave/internal/ts.h`

~~~~text
@brief Free-atom parameters and volume response of periodic TS dispersion.
Quantum ESPRESSO 7.6 Modules/tsvdw.f90, GetVdWParam and tsvdw_energy.
~~~~

**[440]** `include/atomiverse/cpu/gpw/internal/xdm_dispersion.h`

~~~~text
Geometry-only free-atom XDM energy + analytic forces matching the
Becke–Johnson combination rules and BJ damping used by postg / QE
(`PW/src/xdm_dispersion.f90`, Otero-de-la-Roza & Johnson):
~~~~

**[441]** `include/atomiverse/cpu/planewave/internal/convergence.h`

~~~~text
The common upper bound for CPU and CUDA band solves is
‖Hψ − εψ‖₂ < 0.1·tol [Ha], where tol is
the SCF tolerance on the unmixed density L2 residual. The factor keeps the
band error an order of magnitude under the density error it feeds, the
same ratio QE applies between `ethr` and the density error
(`PW/src/electrons.f90`, `electrons_scf`: `ethr = MIN(ethr, 0.1*dr2/...)`).
~~~~

**[442]** `include/atomiverse/cpu/planewave/internal/convergence.h`

~~~~text
Early SCF iterations do not need converged bands. Following QE's ethr
schedule (`PW/src/electrons.f90` `electrons_scf`, `PW/src/c_bands.f90`),
the threshold starts loose and tightens with the measured density
residual r_i:
~~~~

**[443]** `include/atomiverse/cpu/planewave/internal/core_correction.h`

~~~~text
With f_s(q) = 4π/Ω ∫₀^{r_msh} r² ρ_c,s(r) j₀(qr) dr tabulated on the shared
RadialTable q grid (QE 7.6 `upflib/rhoc_mod.f90` `init_tab_rhc`,
`interp_rhc`, `interp_drhc`, and `PW/src/set_rhoc.f90`):
~~~~

**[444]** `include/atomiverse/cpu/planewave/internal/core_correction.h`

~~~~text
The slope is the exact q-derivative of the interpolated value
(RadialTable::slope), so the core energy and its strain derivative see
the same tabulated function. XC sees ρ_v + ρ_c (half the core per spin
channel); the double-counting and Hartree terms see ρ_v only. The force
on atom a is Ω Σ_G Re[i G V_xc*(G) e^{−iG·R_a}] f_s(|G|) and the core
strain term adds Ω Σ_G Re[V_xc*(G) slope(G)] G_i G_j (QE 7.6
`PW/src/force_cc.f90`, `PW/src/stres_cc.f90`); the volume part already
sits in the XC point virial of the augmented density.
~~~~

**[445]** `include/atomiverse/cpu/planewave/internal/nc_potential.h`

~~~~text
QE 7.6 `Modules/read_pseudo.f90` `readpp`: `rcut = 10.0`; the integration
prefix `msh` ends at the first mesh point beyond it and is made odd for
Simpson (`msh = 2*((msh+1)/2) - 1`). `upflib/vloc_mod.f90` `init_tab_vloc`
(including its G = 0 term) and `upflib/rhoc_mod.f90` integrate that
prefix only; the long numerical tail of a UPF local potential otherwise
shifts the energy by ~1e-5 Ha.
~~~~

**[446]** `include/atomiverse/cpu/planewave/internal/periodic_d2.h`

~~~~text
@file cpu/planewave/internal/periodic_d2.h
@brief Periodic Grimme D2 on the host: per-species pair parameters and the
       energy/force/virial lattice sum (QE 7.6 `mm_dispersion.f90`).
~~~~

**[447]** `include/atomiverse/cpu/planewave/internal/projector_harmonics.h`

~~~~text
Convention: h_lm(q) = |q|^l Y_lm(q̂), a homogeneous Cartesian polynomial
of degree l, with the L²(S²)-normalized real harmonics Y_lm of QE 7.6
Modules/ylmr2.f90 (∫ Y_lm Y_l'm' dΩ = δ_ll' δ_mm'). The component index
is m + l for m = −l..l (sin-type m < 0, cos-type m > 0, no Condon–Shortley
sign); QE orders a shell (0, +1, −1, +2, −2, …) and carries the
Condon–Shortley sign. The two sets differ by a signed permutation inside
each l shell, and every KB quantity sums Σ_m |β_lm⟩⟨β_lm| over a whole
shell, so energies, forces and stress are independent of the choice (the
addition theorem). The projector phase is (−i)^l, QE 7.6
upflib/init_us_2_acc.f90 `pref = (0.d0, -1.d0)**nhtol`.
~~~~

**[448]** `include/atomiverse/cpu/planewave/internal/pw_forces.h`

~~~~text
With overlaps c_{bi} = Σ_G β_i(G)* ψ_b(G) and the derivative panels
∂β_i/∂R_α = −i q_α β_i (q = G + k), F_α += −2 Σ_b w_k f_b Re[(D c)* ∂c/∂R_α],
QE `PW/src/force_us.f90:force_us`. All bands of one projector channel are
contracted with one complex GEMM per panel. The force+stress path forms
the same moments inside `nonlocal_frozen_virial` (frozen_operator_virial.h)
to share its overlaps; a change to either must keep the two in step.
@param modes Wavefunction G-sphere of the block's k-point (q in 1/Bohr).
@param projectors Per-atom KB projector panels (β_G, D [Ha]) on @p modes.
@param bands Final band coefficients, occupations and k weight.
@param forces_ha_bohr Per-atom accumulator [Ha/Bohr]; one entry per atom
       of @p projectors, incremented in place.
~~~~

**[449]** `include/atomiverse/cpu/planewave/internal/pw_radial_derivatives.h`

~~~~text
S(g) = ∫₀^{r_msh} r [r V(r) + Z erf(r)] j₀(gr) dr and dS/dg, regular and
even in g including g = 0 (QE 7.6 upflib/vloc_mod.f90 `init_tab_vloc`
tabulates the same erf-screened integrand over the same msh prefix,
NcPotentialData::cutoff_points).
@param data Admitted NC species. @param g |G| [1/Bohr], ≥ 0.
@param slope Whether to integrate dS/dg (else slope = 0).
@return {S(g), dS/dg} in Ha·Bohr³ and Ha·Bohr⁴ before the 4π/Ω factor.
~~~~

**[450]** `include/atomiverse/cpu/planewave/internal/pw_radial_derivatives.h`

~~~~text
Tabulates nc_vloc_short_range_jet on kRadialTableStep and adds the
analytic erf-Coulomb part −Z e^{−g²/4}/g² per g, as QE 7.6
upflib/vloc_mod.f90 `interp_vloc` / `interp_dvloc` do. The g = 0 finite
part is evaluated once exactly. Not thread-safe.
~~~~

**[451]** `include/atomiverse/cpu/planewave/internal/pw_setup.h`

~~~~text
@brief Radial → G-space form factor v(G) of the NC local potential
       [Hartree], one value per G of `gv` (QE `vloc_mod.f90` route:
       erf-screened quadrature + analytic screened-Coulomb transform;
       the G = 0 entry carries the finite "αZ" part only).
~~~~

**[452]** `include/atomiverse/cpu/planewave/internal/mp1_fill.h` (was `include/atomiverse/cpu/planewave/internal/qe_mp1.h`)

~~~~text
QE 7.6 Modules/{wgauss,w1gauss}.f90 clip the exponential argument,
but keep the Hermite polynomials at the actual energy difference.
Apply this convention only to collinear PW MP1, after the shared μ search.
~~~~

**[453]** `include/atomiverse/cpu/planewave/internal/signed_spin_gga.h` (was `include/atomiverse/cpu/planewave/internal/qe_spin_gga.h`)

~~~~text
QE 7.6 XClib/qe_funct_corr_lda_lsda.f90, pw_spin. These rounded
PW92 coefficients and the exact endpoint differ from libxc's PW_MOD.
Compute all radial terms once, even when gcc_spin caps the polarization.
~~~~

**[454]** `include/atomiverse/cpu/planewave/internal/signed_spin_gga.h` (was `include/atomiverse/cpu/planewave/internal/qe_spin_gga.h`)

~~~~text
gcc_spin rejects exterior points before pbec_spin regularizes
physical endpoints (QE 7.6 XClib/qe_funct_corr_gga.f90).
~~~~

**[455]** `include/atomiverse/cpu/planewave/internal/radial_table.h`

~~~~text
QE 7.6 `dq = 0.01` (upflib/uspp_data.f90, "space between points in the
pseudopotential tab"), shared by its β, atomic-wavefunction, ρ_atom and
local-potential tables.
~~~~

**[456]** `include/atomiverse/cpu/planewave/internal/radial_table.h`

~~~~text
QE 7.6 tabulates every radial integral once on a uniform q grid
(upflib/beta_mod.f90 `init_tab_beta`, upflib/vloc_mod.f90
`init_tab_vloc`) and evaluates per vector by interpolation
(`interp_beta`, `interp_vloc`, `interp_dvloc`): with x = q/dq,
i = ⌊x⌋, p = x − i,
~~~~

**[457]** `include/atomiverse/electronic/pbe_parameters.h`

~~~~text
QE 7.6 XClib/qe_funct_exch_gga.f90, PW86. gcx_spin masks
only the gradient correction, keeping Slater exchange.
~~~~

**[458]** `include/atomiverse/electronic/pz81.h`

~~~~text
@file
@brief Slater exchange and original Perdew–Zunger correlation (PRB 23,
5048, 1981), as in QE 7.6 XClib/qe_funct_corr_lda_lsda.f90, iflag=1.
~~~~

**[459]** `src/cpu/electronic/smearing.cpp`

~~~~text
Fermi–Dirac cutoffs of QE 7.6: Modules/wgauss.f90 returns the occupation
limits beyond |x| = maxarg = 200, and Modules/w1gauss.f90 sets the entropy
term to zero beyond |x| = 36.
~~~~

**[460]** `src/cpu/electronic/smearing.cpp`

~~~~text
QE 7.6 PW/src/efermig.f90: bisection stops at |N(mu) - N| < eps = 1e-10
within maxiter = 300 steps.
~~~~

**[461]** `src/cpu/gpw/internal/vdw_df_kernel_data.cpp`

~~~~text
PROVENANCE: kernel and p_α splines match the community RPS tables shipped by
libvdwxc 0.5.0 / Quantum ESPRESSO vdW-DF (Soler et al., PRL 103, 096102
(2009); Dion et al., PRL 92, 246401 (2004)). Transcribed offline; no runtime
file I/O. Float32 storage keeps max relative truncation ~6e-8 (energy safe).
~~~~

**[462]** `src/cpu/planewave/internal/davidson.cpp`

~~~~text
QE PW/src/g_psi.f90 with the kinetic diagonal.
The smooth positive denominator stays finite at
T = ε and approaches T - ε for high-energy modes.
~~~~

**[463]** `src/cpu/planewave/internal/ewald.cpp`

~~~~text
QE 7.5 PW/src/ewald.f90:94-103, revision
770a0b2d12928a67048e2f3da8d10d057e52179e.
Copyright (C) 2001 PWSCF group, GPL; see QE License.
In Hartree, its reciprocal-tail bound is
Q_abs^2*alpha/sqrt(pi)*erfc(G_cut/(2*alpha)). Use sum |q| so the
bound also applies to neutral mixed-sign systems. The real-space
continuum tail has scale pi*Q_abs^2/(volume*alpha^2). A conservative
lattice envelope and Gaussian polynomial provide derivative headroom;
the same dimensionless Gaussian domain controls both sums and Hessians.
~~~~

**[464]** `src/cpu/planewave/internal/nc_potential.cpp`

~~~~text
Ported from Quantum ESPRESSO qe-7.5 upflib/simpsn.f90, simpson,
revision 770a0b2d12928a67048e2f3da8d10d057e52179e,
source blob a9cfb5b33810860f53abbc30a85cb9a8a8618434.
Copyright (C) 2001-2012 Quantum ESPRESSO group.
GNU General Public License; see QE License and this repository LICENSE.
Even meshes use QE's endpoint correction over the full domain.
~~~~

**[465]** `src/cpu/planewave/internal/pw_setup.cpp`

~~~~text
Build atomic wavefunctions in G-space for the initial guess on one
k-sphere; the radial transform is evaluated at q = |k+G|
(QE atwfc_mod.f90: chi_G = (4π/√Ω) ∫ χ(r)·j_l(qr)·r dr).
~~~~

**[466]** `src/cpu/planewave/internal/pw_setup.cpp`

~~~~text
Radial → G-space transform of the local pseudopotential, QE-style
(vloc_mod.f90): V_loc(r) → −Z/r at large r, so the bare integrand
r²·V·j0(Gr) does not decay and the quadrature diverges. Add and
subtract an erf-screened Coulomb: the difference V + Z·erf(r)/r
decays like erfc, and the screened Coulomb has the analytic
transform −(4πZ/ΩG²)·exp(−G²/4).
~~~~

**[467]** `src/cpu/planewave/internal/pw_setup.cpp`

~~~~text
QE 7.6 upflib/gth.f90 gth_grid_for_rho, atmlength (ABINIT group,
DCA, XG, MT, copyright 2000-2010). Last entry of each row gives
the prescribed width for larger valences. Widths are in Bohr.
~~~~

**[468]** `src/cpu/planewave/internal/pw_subspace.cpp`

~~~~text
Initialize subspace with atomic wavefunctions (QE atomic_wfc_mod.f90)
ψ_{nlm}(G) = i^l · Y_lm(Ĝ) · chi_G(G) · exp(-iG·R)
~~~~

**[469]** `src/cpu/planewave/internal/ts_dispersion.cpp`

~~~~text
@brief Periodic PBE TS following Quantum ESPRESSO 7.6 Modules/tsvdw.f90.
See regressions/pw/ts-dispersion for the sparse chain rule and units.
~~~~

**[470]** `src/cpu/planewave/pw_solver.cpp`

~~~~text
QE PW/src/forces.f90 removes drift from the combined force.
~~~~

## Libxc

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/planewave/internal/signed_spin_gga.h` (was `include/atomiverse/cpu/planewave/internal/qe_spin_gga.h`) | from libxc | not stated | not stated | not stated | 453 |
| `include/atomiverse/cpu/xc/internal/pade.h` | ported | not stated | not stated | not stated | 408 |
| `include/atomiverse/cuda/xc/xc_pade.cuh` | mirror | not stated | not stated | not stated | 409 |
| `include/atomiverse/electronic/gpw_pbe_spin_density.h` | follow | not stated | not stated | not stated | 410 |
| `include/atomiverse/electronic/internal/pbe_low_density.h` (was `include/atomiverse/electronic/internal/pbe_libxc722.h`) | cites | `gga.c` | 7.2.2 | not stated | 471 |
| `include/atomiverse/electronic/vwn5_endpoint.h` | cites | `maple/lda_exc/lda_c_vwn.mpl`, `maple/vwn.mpl` | not stated | not stated | 472 |
| `src/cpu/xc/wb97m/generated_helpers.inc` | from libxc | `src/maple2c/mgga_exc/hyb_mgga_xc_wb97mv.c`, `python/mgga_exc/hyb_mgga_xc_wb97mv.py` | 7.1.2 | MPL-2.0 | 473 |
| `src/cpu/xc/wb97m/generated_point.inc` | from libxc | `src/maple2c/mgga_exc/hyb_mgga_xc_wb97mv.c`, `python/mgga_exc/hyb_mgga_xc_wb97mv.py` | 7.1.2 | MPL-2.0 | 474 |
| `src/cpu/xc/wb97m/kernel.cpp` | adapted from | `src/work_mgga_inc.c`, `src/functionals.c`, `src/hyb_mgga_xc_wb97mv.c` | 7.1.2 | MPL-2.0 | 475, 476 |
| `src/cpu/xc/wb97m/kernels.inc` | cites | not stated | not stated | MPL-2.0 | 477 |
| `src/cpu/xc/wb97m/math.inc` | ported from | not stated | 7.1.2 | MPL-2.0 | 478 |
| `src/cpu/xc/xc_functional.cpp` | cites | `maple/vwn.mpl`, `libxc/maple/lda_c_pw.mpl`, `libxc/src/work_lda.c` | not stated | not stated | 479, 480 |
| `src/cpu/xc/xc_gga.cpp` | as in | `maple/{gga_exc/gga_x_ityh,attenuation}.mpl` | 7.0.0 | not stated | 481 |

**[471]** `include/atomiverse/electronic/internal/pbe_low_density.h` (was `include/atomiverse/electronic/internal/pbe_libxc722.h`)

~~~~text
See LibXC 7.2.2 gga.c and work_gga_vxc_pol for IDs 101 and 130.
Derivatives are of n epsilon at sanitized inputs, without the outer Jacobian.
~~~~

**[472]** `include/atomiverse/electronic/vwn5_endpoint.h`

~~~~text
VWN5: S. H. Vosko, L. Wilk and M. Nusair, Can. J. Phys. 58, 1200 (1980),
parametrization V. Channel constants in Hartree (A_Ha = A_Ry / 2) and the
spin-interpolation law as libxc `maple/lda_exc/lda_c_vwn.mpl` /
`maple/vwn.mpl` (XC_LDA_C_VWN, id 7).
~~~~

**[473]** `src/cpu/xc/wb97m/generated_helpers.inc`

~~~~text
SPDX-License-Identifier: MPL-2.0
Copyright (C) 2015 Narbe Mardirossian and Susi Lehtola
From libxc 7.1.2, src/maple2c/mgga_exc/hyb_mgga_xc_wb97mv.c.
Upstream SHA256: b712f5d08b86339a308d222eee8f2e19a00b50aa0d13a28172948c943a7d64e7
Generated upstream by python/libxc_codegen.py from
python/mgga_exc/hyb_mgga_xc_wb97mv.py. Only EXC and VXC retained.
Unused parameters and forwarding helpers removed after specialization.
Literal xc_powr calls use the oracle compiler's folded hex values.
Local changes: generic over real_t (binary64 and double-double, see
kernels.inc); the derivatives of b97_u*, b97mv_p, b97mv_ww and b97mv_wx_os
use cancellation-free closed forms (exact as tau -> 0 and at tiny density).
MPL 2.0 terms: see MPL-2.0.txt alongside this file.
~~~~

**[474]** `src/cpu/xc/wb97m/generated_point.inc`

~~~~text
SPDX-License-Identifier: MPL-2.0
Copyright (C) 2015 Narbe Mardirossian and Susi Lehtola
From libxc 7.1.2, src/maple2c/mgga_exc/hyb_mgga_xc_wb97mv.c.
Upstream SHA256: b712f5d08b86339a308d222eee8f2e19a00b50aa0d13a28172948c943a7d64e7
Generated upstream by python/libxc_codegen.py from
python/mgga_exc/hyb_mgga_xc_wb97mv.py. Only EXC and VXC retained.
Literal xc_powr calls use the oracle compiler's folded hex values.
Local change: generic over real_t (binary64 and double-double).
MPL 2.0 terms: see MPL-2.0.txt alongside this file.
~~~~

**[475]** `src/cpu/xc/wb97m/kernel.cpp`

~~~~text
SPDX-License-Identifier: MPL-2.0
Copyright (C) 2015 Narbe Mardirossian and Susi Lehtola
Screening adapted from libxc 7.1.2 src/work_mgga_inc.c (M.A.L. Marques,
2006–2018; X. Andrade, 2019) and src/functionals.c. See MPL-2.0.txt.
~~~~

**[476]** `src/cpu/xc/wb97m/kernel.cpp`

~~~~text
libxc 7.1.2 src/hyb_mgga_xc_wb97mv.c, par_wb97m_v.
VV10 is a separate nonlocal contribution and is not invoked here.
~~~~

**[477]** `src/cpu/xc/wb97m/kernels.inc`

~~~~text
SPDX-License-Identifier: MPL-2.0
The libxc omegaB97M kernels for one real type. Included once per type into
its own namespace, which provides real_t, xc_mgga_out_params and the
elementary functions (sqrt, cbrt, exp, expm1, log, log1p, pow, erf, hypot).
~~~~

**[478]** `src/cpu/xc/wb97m/math.inc`

~~~~text
SPDX-License-Identifier: MPL-2.0
Copyright (C) 2006-2007 M.A.L. Marques
Copyright (C) 2019 X. Andrade
Ported from libxc 7.1.2 src/util.h (see MPL-2.0.txt).
~~~~

**[479]** `src/cpu/xc/xc_functional.cpp`

~~~~text
── VWN-RPA parameters (libxc maple/vwn.mpl, RPA columns) ────────────────
XC_LDA_C_VWN_RPA (id 8): same Pade form as VWN5, RPA (A, x0, b, c).
~~~~

**[480]** `src/cpu/xc/xc_functional.cpp`

~~~~text
libxc source studied: libxc/maple/lda_c_pw.mpl and libxc/src/work_lda.c.
~~~~

**[481]** `src/cpu/xc/xc_gga.cpp`

~~~~text
Short-range attenuation from Iikura/Tawada, as in libxc 7.0.0
maple/{gga_exc/gga_x_ityh,attenuation}.mpl.
~~~~

## MOPAC

Some comments call this program "AM1 reference" or "NDDO reference". The source paths they give (`src/models/parameters_for_AM1_C.F90`) follow the same scheme as the ones that name MOPAC.

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/semiempirical/nddo_density.h` | reference | `densit.F90`, `src/matrix/densit.F90` | not stated | not stated | 482 |
| `include/atomiverse/cpu/semiempirical/nddo_hcore.h` | reference, port of | `hcore.F90` | not stated | not stated | 483, 484, 485 |
| `include/atomiverse/semiempirical/am1_parameters.h` | ported from, reference | `src/models/parameters_for_AM1_C.F90`, `src/models/parameters_C.F90`, `conref_C.F90` | not stated | not stated | 486, 487 |
| `src/cpu/semiempirical/nddo_density.cpp` | reference | `densit.F90` | not stated | not stated | 488, 489 |
| `src/cpu/semiempirical/nddo_fock.cpp` | reference | not stated | not stated | not stated | 490 |
| `src/cpu/semiempirical/nddo_hcore.cpp` | reference | `hcore.F90` | not stated | not stated | 491 |
| `src/cpu/semiempirical/nddo_overlap.cpp` | reference | not stated | not stated | not stated | 492 |
| `src/cpu/semiempirical/nddo_system.cpp` | cites | `calpar.F90` | not stated | not stated | 493 |
| `src/cpu/semiempirical/nddo_two_electron.cpp` | reference | not stated | not stated | not stated | 494 |
| `src/semiempirical/am1_parameters.cpp` | ported from, reference | `src/models/parameters_for_AM1_C.F90`, `src/models/parameters_C.F90`, `src/models/calpar.F90` | not stated | not stated | 495, 496 |
| `src/semiempirical/mndo_parameters.cpp` | cites | `src/models/parameters_for_mndo_C.F90`, `src/models/parameters_C.F90`, `calpar.F90` | 052691223d19935a89f0fe18cd12301bd83e4201 | not stated | 497 |
| `src/semiempirical/pm3_parameters.cpp` | cites | `src/models/parameters_for_PM3_C.F90`, `src/models/parameters_C.F90`, `calpar.F90` | 052691223d19935a89f0fe18cd12301bd83e4201 | not stated | 498 |
| `src/semiempirical/rm1_parameters.cpp` | cites | `src/models/parameters_for_RM1_C.F90`, `src/models/calpar.F90`, `conref_C.F90` | v23.1.2 | Apache-2.0 | 499 |

**[482]** `include/atomiverse/cpu/semiempirical/nddo_density.h`

~~~~text
@brief Builds packed lower-triangle density matrices using NDDO reference densit.F90.

Coefficients are row-major C(i, j) values. The occupation branches mirror
AM1 reference's `src/matrix/densit.F90`; each orbital-range sum
Σₖ C(i,k) C(j,k) is one BLAS `dsyrk` into a retained dense scratch.
~~~~

**[483]** `include/atomiverse/cpu/semiempirical/nddo_hcore.h`

~~~~text
@brief Builds the NDDO one-electron matrix in NDDO reference hcore.F90 order.
~~~~

**[484]** `include/atomiverse/cpu/semiempirical/nddo_hcore.h`

~~~~text
@brief Port of hcore.F90 for AM1 one-center plus s/p two-center terms.
~~~~

**[485]** `include/atomiverse/cpu/semiempirical/nddo_hcore.h`

~~~~text
@brief Port of hcore.F90's same-atom `uspd` diagonal initialization.
~~~~

**[486]** `include/atomiverse/semiempirical/am1_parameters.h`

~~~~text
The table in this module is intentionally a data layer, not an algorithm.
Values are ported from AM1 reference `src/models/parameters_for_AM1_C.F90`
and orbital/core metadata from `src/models/parameters_C.F90`.
`cpu::semiempirical::NDDOSolver` consumes them through the typed
`AM1Parameter` shape instead of NDDO reference's global arrays.
~~~~

**[487]** `include/atomiverse/semiempirical/am1_parameters.h`

~~~~text
MOPAC's default fundamental constants are 2018 CODATA
(`conref_C.F90` `fpcref(1,9)` = e·N_A·10⁻³/4.184). The legacy 23.061
(`fpcref(2,9)`, only selected by the `OLDCON` keyword) shifts ΔHf by
~8·10⁻³ kcal/mol on a triatomic — the entire residual against OpenMOPAC's
own RM1 reference output for CO₂ before this was corrected.
~~~~

**[488]** `src/cpu/semiempirical/nddo_density.cpp`

~~~~text
@file src/cpu/semiempirical/nddo_density.cpp
@brief NDDO reference densit.F90 port for NDDO density matrices.
~~~~

**[489]** `src/cpu/semiempirical/nddo_density.cpp`

~~~~text
densit.F90: P = sign · (full · Σ_{nl2..nu2} + frac · Σ_{nl1..nu1}) + d.
~~~~

**[490]** `src/cpu/semiempirical/nddo_fock.cpp`

~~~~text
@file src/cpu/semiempirical/nddo_fock.cpp
@brief NDDO reference fock1/wstore/helect ports for NDDO methods.
~~~~

**[491]** `src/cpu/semiempirical/nddo_hcore.cpp`

~~~~text
@file src/cpu/semiempirical/nddo_hcore.cpp
@brief NDDO reference hcore.F90 one-center initialization port.
~~~~

**[492]** `src/cpu/semiempirical/nddo_overlap.cpp`

~~~~text
@file src/cpu/semiempirical/nddo_overlap.cpp
@brief AM1 reference diat/h1elec overlap port.
~~~~

**[493]** `src/cpu/semiempirical/nddo_system.cpp`

~~~~text
calpar.F90 dipole and quadrupole screening roots at 27.21 eV/Hartree
(same five secant updates as tests/semiempirical/calpar_helpers.h).
~~~~

**[494]** `src/cpu/semiempirical/nddo_two_electron.cpp`

~~~~text
@file src/cpu/semiempirical/nddo_two_electron.cpp
@brief AM1 reference reppd/rotatd/w2mat s/p two-electron integral port.
~~~~

**[495]** `src/semiempirical/am1_parameters.cpp`

~~~~text
@file src/semiempirical/am1_parameters.cpp
@brief AM1 parameter table ported from AM1 reference.
~~~~

**[496]** `src/semiempirical/am1_parameters.cpp`

~~~~text
Provenance: AM1 reference `src/models/parameters_for_AM1_C.F90`,
`src/models/parameters_C.F90`, and `src/models/calpar.F90`. NDDO reference
pseudo entries 102/104/106 (capped bond and sparkles) are intentionally
excluded because Atomiverse species are real atomic numbers.
~~~~

**[497]** `src/semiempirical/mndo_parameters.cpp`

~~~~text
Fitted values: OpenMOPAC 052691223d19935a89f0fe18cd12301bd83e4201,
src/models/parameters_for_mndo_C.F90. Occupations/principal shells:
src/models/parameters_C.F90. Derived dd/qq/am/ad/aq/eisol: calpar.F90,
evaluated using the modern Hartree conversion 27.211386245988 eV.
No AM1-derived entries or heavy-element pair corrections are inherited.
~~~~

**[498]** `src/semiempirical/pm3_parameters.cpp`

~~~~text
Fitted values: OpenMOPAC 052691223d19935a89f0fe18cd12301bd83e4201,
src/models/parameters_for_PM3_C.F90. Occupations/principal shells:
src/models/parameters_C.F90. Derived dd/qq/am/ad/aq/eisol: calpar.F90,
evaluated using the modern Hartree conversion 27.211386245988 eV.
No AM1-derived entries or heavy-element pair corrections are inherited.
~~~~

**[499]** `src/semiempirical/rm1_parameters.cpp`

~~~~text
Electronic parameters from Rocha et al., J. Comput. Chem. 27, 1101 (2006),
as distributed in MOPAC v23.1.2 `src/models/parameters_for_RM1_C.F90`
(Apache-2.0).

The derived columns (`dd`, `qq`, `am`, `ad`, `aq`, `eisol`) are **not**
published parameters: MOPAC computes them in `src/models/calpar.F90` from
the active parameter set, at `ev = 27.211386245988` (2018 CODATA,
`conref_C.F90` `fpcref(1,4)`). Because RM1 rewrites the two-electron
parameters (gss/gsp/gpp/gp2/hsp) as well as uss/upp, none of them can be
obtained by perturbing the AM1 value — each is recomputed here from this
table's own row. `tests/semiempirical/test_nddo_parameters_calpar_derived.cpp`
re-derives all six for every AM1 and RM1 row and fails if they drift.
~~~~

## DFTB.org parameter sets and DFTB+

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h` | cites | not stated | 3ob-3-1, mio-1-1 | CC-BY-SA-4.0 | 500 |
| `include/atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h` | transcribed | not stated | 3ob-3-1 | CC-BY-SA-4.0 | 501 |
| `include/atomiverse/cpu/semiempirical/basis_data/dftb_mio_hh_sk.h` | transcribed | `H-H.skf` | mio-1-1 | not stated | 502 |
| `include/atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h` | transcribed | `C-C.skf` | mio-1-1 | not stated | 503 |
| `include/atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h` | transcribed | not stated | not stated | not stated | 504 |
| `include/atomiverse/cpu/semiempirical/dftb0.h` | transcribed | not stated | mio-1-1 | not stated | 505 |
| `include/atomiverse/cpu/semiempirical/dftb2.h` | transcribed | not stated | mio-1-1 | not stated | 506 |
| `include/atomiverse/cpu/semiempirical/internal/dftb_gamma.h` | transcribed | `accuracy.F90`, `shortgammafuncs.F90` | DFTB+ 24.1 | GPL-2.0-only, LGPL-3.0-or-later | 507, 508, 509 |
| `include/atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h` | derived from | not stated | not stated | GPL-2.0-only, LGPL-3.0-or-later | 510 |
| `src/cpu/semiempirical/dftb0.cpp` | transcribed | not stated | mio-1-1 | not stated | 511 |
| `src/cpu/semiempirical/dftb2.cpp` | cites | `linrespcommon.F90` | not stated | not stated | 512 |
| `src/cpu/semiempirical/dftb3.cpp` | transcribed | not stated | mio-1-1 | not stated | 513 |

**[500]** `include/atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h`

~~~~text
Provenance:
  * Source artifact: DFTB.org **3ob-3-1** parameter-release README,
    "List of all atomic Hubbard derivatives (atomic units)",
    https://github.com/dftbparams/3ob (not a journal table number).
  * License / attribution: CC-BY-SA-4.0, (c) 2017 M. Elstner (KIT).
  * Method paper (DFTB3): M. Gaus, Q. Cui, M. Elstner, *J. Chem. Theory
    Comput.* **7**, 931–948 (2011), DOI 10.1021/ct100684s.
  * Parameter-set paper (3OB): M. Gaus, A. Goez, M. Elstner, *J. Chem.
    Theory Comput.* **9**, 338–354 (2013), DOI 10.1021/ct300849w.
    These are distinct papers; the author lists must not be merged.
  * Units: Hartree (atomic units), matching DFTB+ `HubbardDerivs`.
  * ζ = 4.00 (DFTB+ `DampXHExponent`, the γ^h X–H damping exponent) is
    applied by molecular ThreeOb to all pairs containing H, including
    H–H. MioSketch uses undamped interactions.
  * No published mio-1-1 \(U^{\mathrm d}\) set exists; 3ob supersedes MIO
    and ships its own derivatives.

Unverified: DOI 10.1021/ct300849w is paywalled and was not opened; the
numbers below are taken from the parameter release (the values DFTB+ users
actually feed to `HubbardDerivs`), not from a paper table. This header
does not claim a paper table number.
~~~~

**[501]** `include/atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h`

~~~~text
Transcribed offline from DFTB.org 3ob-3-1 `.skf` files (CC-BY-SA 4.0;
Gaus, Goez, Elstner, J. Chem. Theory Comput. 2013, 9, 338–354;
DOI 10.1021/ct300849w). In-tree data only — nothing is parsed at
build, test, or run time.
~~~~

**[502]** `include/atomiverse/cpu/semiempirical/basis_data/dftb_mio_hh_sk.h`

~~~~text
Transcribed offline from DFTB.org / dftbparams mio-1-1 `H-H.skf`
(Elstner et al., Phys. Rev. B 58, 7260 (1998)). In-tree data only —
no runtime `.skf` parser. Distances in the SK grid and repulsive
splines are in **Bohr**; integral energies in **Hartree** (DFTB+
convention). Public ATV conversion to eV/Å is done at use site.
~~~~

**[503]** `include/atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h`

~~~~text
── Element rows (H, C, N, O) ──────────────────────────────────────────
Onsite energies and Hubbard U: transcribed mio-1-1 (Ha→eV) for **every**
element here, not just H — e.g. C reads Es = −0.50489172 Ha and Us = 0.3647
Ha straight from `C-C.skf`. DFTB+ uses the s-shell U when
`OrbitalResolvedSCC = No` (its default), which is what these rows carry;
perturbing Us in the .skf moves the DFTB+ energy and perturbing Up/Ud does
not.
~~~~

**[504]** `include/atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h`

~~~~text
Provenance:
  * Source artifact: DFTB+ manual appendix `app:spinconst`
    (`doc/dftb+/manual/spin_constants.tex`), citing C. Köhler, PhD thesis,
    University of Paderborn (2004).
  * Peer-reviewed statement: Köhler, Frauenheim, Hourahine, Seifert,
    Sternberg, *J. Phys. Chem. A* **111**, 5622–5629 (2007),
    DOI 10.1021/jp068802p.
  * Units: Hartree (atomic units), matching DFTB+ `SpinConstants`.
    Input order is DFTB+ (second shell index varies fastest:
    \(w_{ss}, w_{sp}, w_{ps}, w_{pp}\)).

Unverified: DOI 10.1021/jp068802p was not opened. The defining equations
are taken from Moradi et al., arXiv:2405.05761 eqs. (2)–(3) and the DFTB+
input convention, not from a transcribed paper table.
~~~~

**[505]** `include/atomiverse/cpu/semiempirical/dftb0.h`

~~~~text
Electronic tight-binding without self-consistent charge: Slater–Koster
H0/S from static in-tree tables, generalized eigen, band energy + pair
repulsive. Forces, when requested, are the closed-form non-SCC gradient
(Hellmann–Feynman + Pulay + repulsive) — not a finite difference, and
with no Hubbard / γ / Δq term (contrast @ref DFTB2). Tables:
all ordered H/C/N/O pairs from transcribed DFTB.org mio-1-1
(`basis_data/dftb_mio_sk_tables.h` via `internal/mio_sk_table.h` /
`MioSketchPair`). Supported Z: 1, 6, 7, 8; any other element throws.
~~~~

**[506]** `include/atomiverse/cpu/semiempirical/dftb2.h`

~~~~text
DFTB.org **mio-1-1** H/C/N/O: onsite energies, Hubbard U, the full
two-centre SK grids and the spline repulsive, all transcribed from the
released `.skf` by `tools/gen_dftb_mio_tables.py`
(`basis_data/dftb_mio_sk_tables.h`).
~~~~

**[507]** `include/atomiverse/cpu/semiempirical/internal/dftb_gamma.h`

~~~~text
Family oracle is DFTB+ 24.1. Full γ is assembled as:
\f[ \gamma_{AB}(R) = \frac{1}{R} - S(\tau_A,\tau_B,R),\quad
    \tau = \frac{16}{5} U = 3.2\,U \f]
with on-site \f$\gamma_{AA}=U_A\f$. The short-range piece \f$S\f$ is the
published Elstner form (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998),
DOI 10.1103/PhysRevB.58.7260, with the review-article sign convention);
DFTB+ calls the same expression `expGamma`. Written from the paper, not
transcribed from DFTB+ — that code is LGPL-3.0 and cannot be absorbed by
this GPL-2.0-only tree. DFTB+ is the numerical oracle here, never the
source.
~~~~

**[508]** `include/atomiverse/cpu/semiempirical/internal/dftb_gamma.h`

~~~~text
DFTB+ `accuracy.F90` pins (a.u.).
~~~~

**[509]** `include/atomiverse/cpu/semiempirical/internal/dftb_gamma.h`

~~~~text
Short-range piece `expGamma` [Ha] — DFTB+ `shortgammafuncs.F90`.
Full off-site γ = 1/R − expGamma; on-site is handled as U outside.
~~~~

**[510]** `include/atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h`

~~~~text
Derived from the published DFTB2 functional (Elstner et al., *Phys. Rev. B*
**58**, 7260 (1998), DOI 10.1103/PhysRevB.58.7260) and Ewald's lattice sum
(P. P. Ewald, *Ann. Phys.* **369**, 253 (1921), DOI
10.1002/andp.19213690304) — not transcribed from DFTB+, which is LGPL-3.0
and so cannot be absorbed by this GPL-2.0-only tree. DFTB+ is the numerical
oracle for these terms, never the source.
~~~~

**[511]** `src/cpu/semiempirical/dftb0.cpp`

~~~~text
@file src/cpu/semiempirical/dftb0.cpp
Non-SCC DFTB0 (H/C/N/O): transcribed mio-1-1 SK tables for every pair.
Nuclear forces are the closed-form non-SCC gradient (Hellmann–Feynman +
Pulay + repulsive). There is no SCC shift and no γ term.
~~~~

**[512]** `src/cpu/semiempirical/dftb2.cpp`

~~~~text
Pair-major buffers are column-major X^T, Y^T to BLAS.
X = sqrt(D) Q, Y = X G. Restricted full response has A+B = D+4K
(DFTB+ linrespcommon.F90, actionAplusB). Compute both triangles.
~~~~

**[513]** `src/cpu/semiempirical/dftb3.cpp`

~~~~text
@file src/cpu/semiempirical/dftb3.cpp
SCC-DFTB3 multi-element (H/C/N/O) with transcribed mio-1-1 SK tables.
All ordered pairs share `MioSkTable` / `MioSketchPair` with DFTB0/DFTB2, so
DFTB3 reduces to DFTB2 exactly when charge fluctuations vanish. Nuclear
forces are the CLOSED-FORM gradient at the converged SCC density —
Hellmann–Feynman + Pulay + the second- AND third-order charge-kernel
radial derivatives + repulsive.
~~~~

## OpenMM

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cuda/frame/types.cuh` | follows | `platforms/common/src/kernels/verlet.cc` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 514 |
| `include/atomiverse/cuda/neighbor/neighbor_list.cuh` | after | not stated | not stated | not stated | 515 |
| `include/atomiverse/potentials/internal/gb_obc2.h` | reference | `customgbforces.py` | b399af4 | not stated | 516 |
| `src/cuda/longrange/pme.cu` | follow | `platforms/common/src/kernels/pme.cc` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 517 |
| `src/cuda/neighbor/fused_search.cu` | cites | `platforms/cuda/src/kernels/nonbonded.cu` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 518 |
| `src/cuda/neighbor/hilbert.cuh` | cites | `ComputeContext.cpp` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 519 |
| `src/cuda/neighbor/pair_search.cu` | reference | `platforms/cuda/src/kernels/findInteractingBlocks.cu` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 520 |
| `src/cuda/potentials/internal/cluster_tile.cuh` | reference | `nonbonded.cu`, `findInteractingBlocks.cu` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 521 |
| `src/cuda/potentials/packed_tiles.cu` | reference | `findInteractingBlocks.cu` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | not stated | 522 |
| `src/cuda/potentials/pair_lj_cut_coul_long.cu` | reference | `nonbonded.cu`, `findInteractingBlocks.cu`, `nonbondedExceptions.cc` | 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e | GPL (version not stated) | 202 |

**[514]** `include/atomiverse/cuda/frame/types.cuh`

~~~~text
`ATV_CUDA_PREC_MODE` (double | mixed | single) selects the mode at configure
time; there is no other precision knob. Classical MD follows OpenMM's mixed
strategy (reference: openmm `platforms/common/src/kernels/verlet.cc`,
commit 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e); bit identity with OpenMM is
not a goal.
~~~~

**[515]** `include/atomiverse/cuda/neighbor/neighbor_list.cuh`

~~~~text
Each hook enqueues on the given stream (a `cudaStream_t`) inside the
rebuild, after the CSR masks are final, so a consumer that keeps derived
per-rebuild state (packed tiles) runs exactly when the list changes,
without a separate device decision or launch. Owners remove their hook
before they are destroyed.
@brief Single periodic copy of one cluster for the step (OpenMM
       `singlePeriodicCopy`), from its live coordinates.
~~~~

**[516]** `include/atomiverse/potentials/internal/gb_obc2.h`

~~~~text
OpenMM ReferenceObc::computeBornRadii / computeBornEnergyForces, b399af4.
In OBC-II the moving limits cancel in -d(T/2)/dr. OpenMM's
customgbforces.py GBSAOBC1Force omits the containment term 1/a-l,
so the OBC-I derivative loses l² when b fully encloses a.
~~~~

**[517]** `src/cuda/longrange/pme.cu`

~~~~text
Compile-time spline order and bounded stencil-index wrapping follow the
OpenMM PME kernel architecture, platforms/common/src/kernels/pme.cc,
SHA 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e. The Essmann recurrence
and FFT normalization remain ATV-native; no source is copied. Splines,
mesh and FFT run in force_t; fractional coordinates, influence and energy
stay FP64; forces are added to the fixed-point Frame columns.
~~~~

**[518]** `src/cuda/neighbor/fused_search.cu`

~~~~text
A warp owns one CSR tile, matching the OpenMM warp/tile work partition
(platforms/cuda/src/kernels/nonbonded.cu, SHA
3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e). The geometric predicate and
mask layout remain ATV-native; no OpenMM source is copied. The live entry
count is read on the device and the grid strides over it, so a rebuild
never reports its size to the host.
~~~~

**[519]** `src/cuda/neighbor/hilbert.cuh`

~~~~text
@file cuda/neighbor/hilbert.cuh
@brief 3D Hilbert spatial keys for compact CUDA atom clusters.
Global Gray transform: J. Skilling, AIP Conf. Proc. 707, 381 (2004),
doi:10.1063/1.1751381. OpenMM ComputeContext.cpp uses Hilbert ordering
for large molecules (SHA 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e).
This bit transform is implemented independently; no OpenMM code is copied.
~~~~

**[520]** `src/cuda/neighbor/pair_search.cu`

~~~~text
Algorithm reference: OpenMM platforms/cuda/src/kernels/findInteractingBlocks.cu
at 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e, sortBoxData and
findBlocksWithInteractions: coarse AABBs over 32 blocks, followed by
warp-parallel block AABB rejection. This ATV implementation reuses its own
AABB predicate and CSR count/fill primitives; no OpenMM source is copied.
A centroid grid with an atom-cutoff stencil is not conservative: a cluster
can extend outside its center's cell by arbitrarily many bins.
~~~~

**[521]** `src/cuda/potentials/internal/cluster_tile.cuh`

~~~~text
Algorithm reference: OpenMM nonbonded.cu and findInteractingBlocks.cu,
commit 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e (packed J atoms, warp data
exchange, single periodic copy). The implementation is ATV-native, with
no copied OpenMM source.
~~~~

**[522]** `src/cuda/potentials/packed_tiles.cu`

~~~~text
@file cuda/potentials/packed_tiles.cu
@brief Packed-J tiles from the baked cluster CSR masks (the rebuild-time
       half of the cluster-tile engine, `internal/cluster_tile.cuh`).
Algorithm reference: OpenMM findInteractingBlocks.cu, commit
3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e; implementation ATV-native.
~~~~

## OpenBLAS

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/linalg/internal/cdiis_product.h` | transplanted | `interface/gemm.c` | 0.3.26 | Apache-2.0, BSD-3-Clause | 210 |

## GNU C Library

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/electronic/internal/pbe_low_density.h` (was `include/atomiverse/electronic/internal/pbe_libxc722.h`) | adapted from | `sysdeps/ieee754/dbl-64/s_cbrt.c`, `sysdeps/ieee754/dbl-64/s_log1p.c`, `s_expm1.c` | not stated | GPL-2.0-only, LGPL-2.1, Sun Microsystems permission notice | 523, 524 |

**[523]** `include/atomiverse/electronic/internal/pbe_low_density.h` (was `include/atomiverse/electronic/internal/pbe_libxc722.h`)

~~~~text
Positive finite arguments only. Use the oracle's root rounding even
when a statically linked math library overrides cbrt. The last bit of
phi is amplified by the minority derivative near full polarization.
Adapted from glibc 2.39 sysdeps/ieee754/dbl-64/s_cbrt.c (__cbrt).
Copyright (C) 1997-2024 Free Software Foundation, Inc.
Distributed here under GPL-2.0-only per LGPL-2.1 section 3.
~~~~

**[524]** `include/atomiverse/electronic/internal/pbe_low_density.h` (was `include/atomiverse/electronic/internal/pbe_libxc722.h`)

~~~~text
Adapted from glibc 2.39 sysdeps/ieee754/dbl-64/s_log1p.c and s_expm1.c.
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
Developed at SunPro, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this
software is freely granted, provided that this notice
is preserved.
~~~~

## Sun Microsystems fdlibm (FreeBSD msun, Rust libm)

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/potentials/ewald_erfc.h` | port of | `s_erf.c` | 0.2.16 | Sun Microsystems permission notice | 525 |
| `include/atomiverse/electronic/internal/pbe_low_density.h` (was `include/atomiverse/electronic/internal/pbe_libxc722.h`) | adapted from | not stated | not stated | Sun Microsystems permission notice | 524 |

**[525]** `include/atomiverse/cpu/potentials/ewald_erfc.h`

~~~~text
For x < 1.25, erfc is a vectorized port of FreeBSD msun `s_erf.c` (fdlibm) `erfc`,
via the Rust `libm` 0.2.16 transcription `src/math/erf.rs`; coefficients
and interval boundaries below 1.25 are unchanged:

    Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    Developed at SunPro, a Sun Microsystems, Inc. business.
    Permission to use, copy, modify, and distribute this
    software is freely granted, provided that this notice
    is preserved.
~~~~

## sphere_lebedev_rule and SciPy

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/scf/lebedev_data.h` | cites | `sphere_lebedev_rule.c` | not stated | not stated | 526 |

**[526]** `include/atomiverse/cpu/scf/lebedev_data.h`

~~~~text
Generator parameters taken from John Burkardt's sphere_lebedev_rule.c
(https://people.math.sc.edu/Burkardt/c_src/sphere_lebedev_rule/) and
expanded into explicit Cartesian (x, y, z) coordinates via Oh symmetry
generators. Cross-validated against SciPy 1.15+ lebedev_rule() to
machine precision (max coordinate error < 2e-16, max weight error < 1e-18).
Orders 38, 86, 266, 350, 434 and 770 were generated directly from
SciPy 1.17 lebedev_rule (algebraic degrees 9, 15, 27, 31, 35 and 47
respectively) and verified to integrate every monomial up to their
design degree to < 1e-12.
~~~~

## MetalWalls

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/electrodes/charge_aspc.h` | cites | `src/electrode_charge.F90` | c8ad175d | not stated | 527 |
| `src/cpu/electrodes/charge_aspc.cpp` | cites | `src/electrode_charge.F90`, `src/system.F90` | c8ad175d | not stated | 528 |

**[527]** `include/atomiverse/cpu/electrodes/charge_aspc.h`

~~~~text
MetalWalls warm-starts the iterative (CG) electrode charge solve from a
short history of prior \(Q\) vectors, using Kolafa's ASPC predictor
(J. Comput. Chem. 25, 335 (2004), Eq. 10) applied to flat charge vectors
rather than density matrices. MetalWalls c8ad175d hard-codes the \(K=5\)
row (six history vectors, `src/electrode_charge.F90:572-577`); here the
order is a constructor argument and \(K=5\) reproduces it exactly.
~~~~

**[528]** `src/cpu/electrodes/charge_aspc.cpp`

~~~~text
Oracle: MetalWalls (git c8ad175d, release 20.05) hard-codes the K=5 row of
this family in `src/electrode_charge.F90:572-577` —
B = {22/7, -55/14, 55/21, -22/21, 5/21, -1/42} — and applies it to the six
stored electrode-charge vectors (`QATOMS_NUM_STEPS = 7`,
`src/system.F90:107`) as the CG warm start.
~~~~

## postg

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `include/atomiverse/cpu/gpw/internal/xdm_dispersion.h` | cites | not stated | not stated | not stated | 440 |
| `src/cuda/scf/xdm.cu` | cites | `meshmod.f90`, `wfnmod.f90` | not stated | not stated | 529 |

**[529]** `src/cuda/scf/xdm.cu`

~~~~text
Molecular two-body XDM. See postg meshmod.f90 genmesh and wfnmod.f90
propts, bhole, evalwfn, edisp and the molecular-xdm regression notes.
~~~~

## Other programs

| File | Relation | Their source | Version or commit | Licence stated | Notices |
|---|---|---|---|---|---|
| `src/cpu/gpw/internal/dftd3.cpp` | reference | `model.f90` | not stated | not stated | 530, 531 |
| `src/cpu/scf/dftd4.cpp` | cites | `ewald.f90` | not stated | not stated | 532 |
| `src/cuda/xc/xc_pade.cu` | port of | not stated | not stated | not stated | 533 |

**[530]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
model.f90 weight_references: log-sum-exp normalization and its derivative.
~~~~

**[531]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
model.f90 get_atomic_c6: reference-pair interpolation, both
derivatives.
~~~~

**[532]** `src/cpu/scf/dftd4.cpp`

~~~~text
Multicharge ewald.f90 helpers for optimal α.
~~~~

**[533]** `src/cuda/xc/xc_pade.cu`

~~~~text
@file cuda/xc/xc_pade.cu
@brief Device port of GTH Padé LDA used by cpu::gpw::xc_grid_pade /
       evaluate_xc(XCType::PADE). Constants and formulas are transcribed verbatim
       from src/cpu/xc/pade.cpp so device results match the CPU oracle to
       ~1e-12. All scientific loops are device kernels — no host loops over
       grid points.
~~~~

## Further origin remarks

These comments of our sources name a function, module or file of another program, or
say that a function follows it. They stated no licence. The texts are word for word.

### LAMMPS, further remarks

**[534]** `include/atomiverse/core/lj_type_coeff.h`

~~~~text
Mirrors LAMMPS `pair_coeff i j epsilon sigma [cut_lj]`. A row given for
`(i, i)` is a diagonal; a row for `(i, j)`, `i != j`, is an explicit
cross term that overrides mixing. Rows are symmetric in `(i, j)`.
~~~~

**[535]** `include/atomiverse/core/lj_type_table.h`

~~~~text
The default 12-6 table follows LAMMPS: with r6inv = r⁻⁶,
F·r̂/r = r⁻² r6inv (lj1 r6inv − lj2) and
E = r6inv (lj3 r6inv − lj4) − offset, both for r² < cut_ljsq.
Class2 uses inverse ninth powers for the repulsive terms and the 9-6
prefactors (18, 18, 2, 3) in place of (48, 24, 4, 4).
The r⁻⁴ term is evaluated by `r4_attraction` for r² < r4_cutsq.
~~~~

**[536]** `include/atomiverse/core/pppm_accuracy.h`

~~~~text
The request mirrors `kspace_style pppm <accuracy>` with the
`kspace_modify gewald / mesh / order` overrides, for the ik
differentiation (`differentiation_flag = 0`, no `stagger`), a 3-d periodic
cell (`slab_volfactor = 1`) and point charges (`qdist = 0`).
`two_charge_force` and `q2 = Σq² · qqrd2e` come from `request.unit_system`
(LAMMPS `KSpace::two_charge` and `PPPM::qsum_qsq`). The default system is
lj, where both factors are 1. The mesh this returns is `PPPM::init`.
A later cell change refreshes the Green's function at those counts
(`PPPM::setup`) and does not re-run `set_grid_global`.
~~~~

**[537]** `include/atomiverse/core/precision.h`

~~~~text
`ImageInt` is fixed at int32 regardless of `ATV_ID_SIZE`. LAMMPS packs all
three image counters into one `imageint` (10 bits each in an int32 under
SMALLBIG, 21 bits each in an int64 under `-DLAMMPS_BIGBIG`;
`src/lmptype.h`), so its reach is ±512 or ±2^20 crossings. Atomiverse
stores the three counters unpacked (`kAtom_image`, stride 3); one signed
32-bit counter per component reaches ±2^31 crossings, beyond the BIGBIG
packed range, with no pack/unpack step. A stable run moves an atom by less
than one cell per step, so ±2^31 exceeds any step budget a run can afford;
int64 would double the column for no reachable gain. (The former int8
counter overflowed after ±127 crossings — reached by long diffusive,
transport and NEMD-drift runs.) int32 is also molpy's `ix/iy/iz` dtype, so
the molpy boundary copies images with no narrowing.
~~~~

**[538]** `include/atomiverse/core/system_scalars.h`

~~~~text
Accumulated by `cpu::PairLJCut` (and any future pair evaluator)
alongside `energy`; cleared by `ZeroEnergy` each step. Mirrors
LAMMPS `thermo_style epair` (`thermo.cpp`, keyword `epair`).
~~~~

**[539]** `include/atomiverse/core/system_scalars.h`

~~~~text
Accumulated by `cpu::BondHarmonic` (and any future bond evaluator)
alongside `energy`. Mirrors LAMMPS `thermo_style ebond`.
~~~~

**[540]** `include/atomiverse/core/system_scalars.h`

~~~~text
Accumulated by `cpu::AngleHarmonic` (and any future angle evaluator)
alongside `energy`. Mirrors LAMMPS `thermo_style eangle`.
~~~~

**[541]** `include/atomiverse/core/system_scalars.h`

~~~~text
Accumulated by `cpu::DihedralMultiHarmonic` (and any future dihedral
evaluator) alongside `energy`. Mirrors LAMMPS `thermo_style edihed`.
~~~~

**[542]** `include/atomiverse/core/system_scalars.h`

~~~~text
Accumulated by `cpu::ImproperHarmonic` alongside `energy`. Mirrors
LAMMPS `thermo_style eimp`.
~~~~

**[543]** `include/atomiverse/cpu/communication/comm.h`

~~~~text
Extra-field reverse protocol follows LAMMPS `src/comm.h`, checkout
`a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
~~~~

**[544]** `include/atomiverse/cpu/communication/comm_brick.h`

~~~~text
Extra-field reverse protocol follows LAMMPS `src/comm_brick.h`, checkout
`a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
~~~~

**[545]** `include/atomiverse/cpu/dynamics/deform.h`

~~~~text
**Reference length `L0` (load-bearing).** LAMMPS `fix deform`
snapshots the deformed box edge length at the time the fix is *issued*
-- `set[i].lo_start` / `set[i].hi_start` are captured in
`FixDeform::init()` from `domain->boxlo/boxhi`, NOT from the
simulation-initial box. `Deform` mirrors this: it snapshots `L0` for
the deformed axis on the *first* `launch()` (Deform activation) and
records that step as the time origin. Strain is therefore referenced
to the box at Deform activation, even if earlier MD stages (e.g. an
NPT compression) changed the box edge first.
~~~~

**[546]** `include/atomiverse/cpu/dynamics/deform.h`

~~~~text
| Aspect              | LAMMPS `fix deform`                              | `cpu::md::Deform`                         | Verdict  |
|---------------------|--------------------------------------------------|-------------------------------------------|----------|
| Strain mode         | `erate` = engineering, `trate` = true strain     | `Mode::erate` / `Mode::trate` enum        | aligned  |
| `erate` formula     | `L(t) = L0*(1 + R*t_elapsed)` (engineering)      | `L = L0*(1 + R*t_elapsed)`                | aligned  |
| `trate` formula     | `L(t) = L0*exp(R*t_elapsed)` (true / log strain) | `L = L0*exp(R*t_elapsed)`                 | aligned  |
| Reference length L0 | snapshotted at fix issue (`init()`)              | snapshotted at first `launch()`           | aligned  |
| Time origin         | elapsed from fix-issue step                      | elapsed from activation step              | aligned  |
| Sign convention     | `+R` = stretch, `-R` = compress                  | `+rate` = stretch, `-rate` = compress     | aligned  |
| Axis selection      | per-axis `x`/`y`/`z` keywords                    | `int axis` (0 = x, 1 = y, 2 = z)          | aligned  |
| Remap               | `remap x` (default) -- affine atom remap         | always affine remap (= `remap x`)         | aligned  |
| `remap none` / `v`  | optional non-affine remap modes                  | not here; `NvtSllod` owns `remap v`       | gap      |
| `vel`/`final`/`delta` modes | absolute-velocity / target-length modes  | not supported (deferred, out of scope)    | gap      |
~~~~

**[547]** `include/atomiverse/cpu/dynamics/deform.h`

~~~~text
@brief Per-axis strain mode -- mirrors LAMMPS `fix deform` keywords.
~~~~

**[548]** `include/atomiverse/cpu/dynamics/fix_efield.h`

~~~~text
Field, charge, force and energy follow the run's unit profile (field:
V/Å for `real` and `metal`, V/m for `si`, statvolt/cm for `cgs`, V/cm for
`electron`, V/µm for `micro`, V/nm for `nano`, reduced for `lj`). `qe2f`
is the run's `units.electric_field` conversion, prepared in `build()`.
Unwrapped coordinates use the image flags on Frame,
\(\mathbf{r}^{\mathrm{u}} = \mathbf{r} + H\mathbf{n}\) with the lattice
vectors in the columns of \(H\) (LAMMPS `Domain::unmap`), so orthorhombic
and triclinic cells are both supported.
~~~~

**[549]** `include/atomiverse/cpu/dynamics/fix_langevin.h`

~~~~text
  | Aspect            | LAMMPS `fix langevin`              | This class                          | Verdict |
  |-------------------|-----------------------------------|-------------------------------------|---------|
  | Argument order    | `Tstart Tstop damp seed`          | ctor `(T_start, T_stop, damp, dt, seed)` | aligned (fixed) |
  | Temperature spec  | `Tstart`/`Tstop` linear ramp      | `T_start`/`T_stop` + `set_run_span` ramp | aligned (fixed) |
  | `damp` meaning    | friction *time constant* [time]; γ = 1/damp; `gfactor1 = -m/t_period/ftm2v` (`fix_langevin.cpp:306`) | `damp` [fs], `gfactor1 = -m/(damp·ftm2v)` | aligned |
  | Ramp formula      | `compute_target()`: `delta = (ntimestep-beginstep)/(endstep-beginstep)`, `t_target = t_start + delta·(t_stop-t_start)`, random force ∝ `sqrt(t_target)` (`fix_langevin.cpp:794-802,661`) | identical; `delta` clamped to `[0,1]`; random force ∝ `sqrt(T_live)` | aligned |
  | `seed`            | seeds Marsaglia `RanMars`; positive int (`fix_langevin.cpp:78,84`) | `std::uint32_t` splitmix stream | divergence (RNG by design — see below) |
  | Force formula     | drag + FDT-consistent random kick | Schneider-Stoll drag + random, FDT-consistent | aligned |
  | `scale` keyword   | optional per-type friction scaling | not supported | deferred (spec out-of-scope) |
  | `tally` keyword   | reservoir energy tally             | not supported | deferred (spec out-of-scope) |
  | `zero` keyword    | COM-drift removal                  | not supported | deferred — overlaps `ZeroMomentum` |
  | `angmom`/`omega`  | rotational-DOF thermostatting      | not supported | deferred (spec out-of-scope) |
~~~~

**[550]** `include/atomiverse/cpu/dynamics/fix_langevin.h`

~~~~text
`T_stop` (ctor arg 2, default sentinel `< 0` ⇒ folds to `T_start`)
enables a linear thermostat-setpoint ramp. With the run span
`[nfirst, nlast]` supplied via `set_run_span()` (mirrors LAMMPS
capturing `update->beginstep` / `endstep` at run setup), the live
setpoint each step is
~~~~

**[551]** `include/atomiverse/cpu/dynamics/nose_hoover.h`

~~~~text
`T_stop` (set via `set_T_stop()`, default `= T_start`) enables a
linear thermostat-setpoint ramp. With the run span `[nfirst, nlast]`
supplied via `set_run_span()` (mirrors LAMMPS capturing
`update->beginstep` / `endstep`), the live setpoint each step is
~~~~

**[552]** `include/atomiverse/cpu/dynamics/nose_hoover.h`

~~~~text
Enables a continuous linear ramp from `T_start` to `T_stop` over
the run span set by `set_run_span()`. With `T_stop == T_start`
(the default) there is no ramp. Mirrors the second temperature
argument of LAMMPS `fix nvt temp Tstart Tstop Tdamp`.
~~~~

**[553]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
With `tau_T > 0` mirrors LAMMPS `fix npt temp T_target T_stop tau_T iso
P_target P_target tau_P`. With `tau_T == 0` there is no atom thermostat
and it mirrors `fix nph iso P_target P_target tau_P` (FixNH with
`tstat_flag = 0`): the barostat and its chain run unchanged, and their
masses use the reference temperature t0 — `T_target` when positive
(LAMMPS `ptemp`), otherwise the temperature at the first build (LAMMPS
default). t0 is fixed at the first build and kept across runs, as in
`FixNH::setup`; without a thermostat `T_stop` must stay unset. With
`tau_P == 0` there is no barostat and it mirrors `fix nvt temp T_target
T_stop tau_T` (FixNH with `pstat_flag = 0`): the atom chain, kicks and
drift run unchanged; the box, the barostat chain and the virial are not
touched.
Each of the two NHC objects (one for the atom
KE, one for the barostat KE) is a **Nosé-Hoover chain of length M**
(default `M = 3`, matching LAMMPS `mtchain`/`mpchain`). The chain
provides natural damping of the innermost thermostat-momentum
oscillation that a single-chain integrator cannot absorb, which is
what keeps an over-compressed start-state (large `P_target − P_int`)
from producing the 8000 K-then-freeze ringing an amorphous-polyethylene
LAMMPS comparison exhibited under length-1 chains.
~~~~

**[554]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
`set_couple_xy(true)` mirrors LAMMPS `fix npt … couple xy`: average
the lateral stresses \f$(P_{xx}+P_{yy})/2\f$, keep
\f$\dot\varepsilon_x=\dot\varepsilon_y\f$, and leave \f$z\f$ independent
(no full-ISO three-axis pressure average).
~~~~

**[555]** `include/atomiverse/cpu/dynamics/nose_hoover_nh.h`

~~~~text
`T_stop` (default folds to `T_target` when < 0) enables a linear thermostat
setpoint ramp. With the run span `[nfirst, nlast]` supplied via
`set_run_span()` (mirrors LAMMPS capturing `update->beginstep` /
`endstep` at run setup), the live setpoint each step is
~~~~

**[556]** `include/atomiverse/cpu/dynamics/nve_limit.h`

~~~~text
@brief Construct a capped integrator with positive finite parameters.
@param dt   Timestep [run time units]. Mirrors the global LAMMPS `timestep`.
@param xmax Maximum distance an atom may move in one step [run distance units]
            (LAMMPS `fix nve/limit xmax`). The cap enforces
            `|v|·dt <= xmax` using the Euclidean speed, i.e.
            `|v| <= xmax/dt`.
~~~~

**[557]** `include/atomiverse/cpu/dynamics/nvt.h`

~~~~text
In LAMMPS, `fix nvt` is a single user-facing fix that performs NVE time
integration AND thermostatting, instead of requiring a separate `fix nve`
+ thermostat fix. `NVT` mirrors that ergonomic: one call,
`sim.set_nvt(cpu::md::NVT{dt, T, tau, NVT::Thermostat::CSVR})`, configures
the canonical ensemble — the user no longer wires `set_integrator` +
`set_thermostat` separately, and CSVR is selected *under* NVT rather than as
a free-floating component.
~~~~

**[558]** `include/atomiverse/cpu/dynamics/nvt_sllod.h`

~~~~text
@brief NVT SLLOD with one ERATE direction and `remap v`.
Supply peculiar velocities on input. After integration the Frame holds
laboratory velocities. Shear follows LAMMPS stable_22Jul2025.
Extension uses the reversible split drift.
~~~~

**[559]** `include/atomiverse/cpu/dynamics/nvt_sllod.h`

~~~~text
The step follows LAMMPS `FixNH` + `FixNVTSllod` + `FixDeform`:
`initial_integrate` thermostats with the peculiar KE carried from the
previous `final_integrate` (fresh only on the first step after `build()`,
as `FixNH::setup`), kicks and moves; `final_integrate` kicks, measures
the peculiar KE and thermostats; `end_of_step` deforms the cell and
decides a box flip when a tilt passes half its box length (`flip yes`).
A decided flip forces the next step to reneighbor; its `pre_exchange`
installs the flipped tilts, flips the image flags and remaps.
Ordinary rebuilds wrap with a velocity jump at `pre_exchange`. On a
pending flip, the drift first accounts for crossings deferred during
list reuse in the old basis. Crossings during that drift get only the
position remap in the new basis. Between rebuilds coordinates remain
continuous for the Verlet displacement check.
~~~~

**[560]** `include/atomiverse/cpu/dynamics/velocity_verlet.h`

~~~~text
@param dt Timestep [fs]. Mirrors the global LAMMPS `timestep`
          consumed by `fix nve` via `update->dt`.
~~~~

**[561]** `include/atomiverse/cpu/io/forcefield_coeffs.h` (was `include/atomiverse/cpu/io/lammps_coeffs.h`)

~~~~text
@param path file to parse (any LAMMPS `units` style; angles in degree)
@return typed tables in the file's units, angles in rad
@throws std::runtime_error on unreadable file or malformed rows
@throws std::invalid_argument on unsupported styles (e.g. a hybrid
        member other than charmm / multi/harmonic / fourier, charmm
        weight ≠ 0, an improper style other than cvff, a mixing rule
        other than arithmetic)
~~~~

**[562]** `include/atomiverse/cpu/io/molecular_data.h` (was `include/atomiverse/cpu/io/lammps_data.h`)

~~~~text
@param path Filesystem path to the LAMMPS data file.
@return A populated `cpu::Frame` with topology and (for full) charges.
@throws std::runtime_error if the file cannot be opened, the header is
        inconsistent, a section is unsupported, or a row is malformed.
~~~~

**[563]** `include/atomiverse/cpu/longrange/kspace.h`

~~~~text
A first-class force *family*, sibling to `cpu::Pair` / `cpu::Bond` /
`cpu::Angle` / `cpu::Dihedral`: the force engine composes one KSpace
alongside them (LAMMPS `Force::kspace`, `src/force.h:95`). Concrete styles
(`KSpaceEwald`, `KSpacePME`) implement only the reciprocal-space
`compute()`; the short-range real-space coulomb is a separate evaluator
(`cpu::CoulLong`). The two share the Ewald splitting parameter α.
~~~~

**[564]** `include/atomiverse/cpu/potentials/pair_lj_cut.h`

~~~~text
The pair virial (6 Voigt components) feeds the pressure / barostat
path only; a plain NVE run never consumes it. Disabling it when no
stress consumer is active mirrors LAMMPS's per-step `vflag` gating and
skips both SIMD and scalar virial products. Forces and energy are
unaffected. Enabled by default.
~~~~

**[565]** `include/atomiverse/cpu/record/density_cube_writer.h`

~~~~text
Default stride = 1 (every iteration); 0 is clamped to 1. Bound in a
minimization it follows the LAMMPS `minimize` + `dump` step convention:
the initial state at setup (step 0), the state after every `stride`-th
completed iteration, and the final state when a criterion stops the run
early — the file is overwritten each time, so it ends as the final
state's. `last_step_written()` names the state in the file.
~~~~

**[566]** `include/atomiverse/cpu/task/task_spec.h`

~~~~text
Empty `coeffs`: the single-type `PairLJCut(epsilon, sigma, cutoff)`.
Non-empty `coeffs`: the per-type `PairLJCut(coeffs, cutoff)` (LAMMPS
`init_one` mixing and per-pair cutoffs, `core/lj_type_table.h`); then
`epsilon` and `sigma` must both be 0 — the materializer refuses a payload
that states both a system-wide pair and a table. `r4` mirrors
`set_r4_attraction` and needs `coeffs`. The codec writes the six scalars,
then the LJ rows, then the r⁻⁴ rows, then the tail and energy-shift
bytes.
~~~~

**[567]** `include/atomiverse/cpu/task/task_spec.h`

~~~~text
`s12` / `s13` / `s14` mirror `set_special_bonds` (the per-pair scale
factors LAMMPS applies to atoms one, two or three bonds apart) and
`coulomb` mirrors `set_coulomb_constant`.
~~~~

**[568]** `include/atomiverse/cuda/component/constraint_protocol.cuh`

~~~~text
@brief Add the constraints to `by_type`, keyed by the force-field
       type of the atom owning each one (bond owner row, angle
       centre, water oxygen) — LAMMPS `FixShake::dof(igroup)`: a
       constraint belongs to a group when its central atom does.
       Mirrors `cpu::ConstraintProvider::count_constraints_by_type`.
@param frame The host frame being materialized.
@param by_type Per-type counts, indexed by type id; grown as needed.
~~~~

**[569]** `include/atomiverse/cuda/dynamics/fix_langevin.cuh`

~~~~text
@brief CUDA sibling of `cpu::md::FixLangevin` — Schneider-Stoll
       Langevin thermostat applied as an additive `post_force` kick.
       Mirrors LAMMPS `fix langevin Tstart Tstop damp seed`.
~~~~

**[570]** `include/atomiverse/cuda/dynamics/md.cuh`

~~~~text
@brief CUDA MD preset — a `cuda::Driver<md::Phase>` with the LAMMPS-style
       phase sequence and the 11-method categorical setter API that mirrors
       `cpu::md::MD`.
~~~~

**[571]** `include/atomiverse/cuda/dynamics/nose_hoover_nh.cuh`

~~~~text
Single-GPU scope (`msu-pe-validation` fixed-scope #1). Pressure-sign
is LAMMPS-standard (same as `frame.scalars->stress` and Berendsen). Trotter ordering across the three
MD phases mirrors `cpu::md::NoseHooverNH::launch`:
~~~~

**[572]** `include/atomiverse/cuda/dynamics/nvt_sllod.cuh`

~~~~text
@brief NVT SLLOD with one ERATE direction and `remap v`.
Supply peculiar velocities on input. After integration the Frame holds
laboratory velocities. Shear follows LAMMPS stable_22Jul2025.
Extension uses the reversible split drift.
~~~~

**[573]** `include/atomiverse/cuda/longrange/kspace.cuh`

~~~~text
Mirror of `cpu::KSpace`. A first-class force *family*, sibling to
`cuda::Pair` / `cuda::Bond` / `cuda::Angle` / `cuda::Dihedral`: the force
engine composes one KSpace alongside them (LAMMPS `Force::kspace`,
`src/force.h:95`). Concrete styles (`KSpaceEwald`, `KSpacePME`) implement
only the reciprocal-space `compute()`; the short-range real-space coulomb is
a `Pair` (`cuda::CoulLong`). The two share the Ewald splitting parameter α.
~~~~

**[574]** `include/atomiverse/cuda/potentials/pair_lj_cut.cuh`

~~~~text
The table is completed with LAMMPS `PairLJCut::init_one` semantics
(`core/lj_type_table.h`): unlisted pairs mix from the diagonals
(geometric ε, arithmetic σ and cutoff), a row's own `cutoff` is that
pair's cutoff (unset = `cutoff`), a type with no diagonal has no LJ
site. By default each pair is shifted at its own cutoff. It reads its
record from a read-only device table; the reported neighbor cutoff
is the largest per-pair cutoff.
~~~~

**[575]** `include/atomiverse/cuda/potentials/pair_lj_cut.cuh`

~~~~text
Mirrors LAMMPS `special_bonds lj/coul s12 s13 s14` semantics, with
the same fractional weights as `cpu::PairLJCut` (e.g. Amber
`(0, 0, 0.5)`). The nearest shell wins when one pair has two
topological distances. Every pair whose shell weight is not 1 leaves
the tiles (the neighbor list bakes it out of the masks); a weight
other than 0 and 1 is then restored by a sparse exception pass
(minimum image) as
w · (LJ − offset) inside the pair's own cutoff plus w · r⁻⁴ inside
its r⁻⁴ cutoff — the CPU `factor_lj` result. Fractional weights need
a single GPU (`build()` throws `std::invalid_argument` on ghost rows).
~~~~

**[576]** `python/src/atomiverse/_units.py`

~~~~text
A run's unit style belongs to its driver (``Driver::set_units``): every
parameter, the timestep, temperatures, pressures and the frame are in that
style. A Frame carrying ``meta["units_style"]`` is adapted at the run
boundary and written back in its original units. A Python script mirrors a LAMMPS input
script: :func:`set_units` near the top is its ``units`` command, and every
``MD`` / ``Minimize`` / ``Evaluate`` constructed afterwards without an
explicit ``units=`` runs in that style. A driver keeps the style it was
constructed with, so changing the default later never alters a driver that
already exists.
"""
~~~~

**[577]** `python/src/atomiverse/md/__init__.py`

~~~~text
        ``loop`` is ``[n1, ..., n(N-1)]``: level k runs ``loop[k-1]`` times
        per step of level k+1, and the outermost level steps with ``dt``.
        ``levels`` maps ``bond``, ``angle``, ``dihedral``, ``improper``,
        ``pair`` or ``kspace`` to a level counted from 1 (innermost). Unset
        terms follow LAMMPS: bond innermost, angle with bond, dihedral with
        angle, improper with dihedral, pair outermost, kspace with pair.
        On one rank or one GPU, Langevin acts at the outermost ``post_force``
        with the outer timestep. Use ``set_run_span`` to ramp across runs.
        The first ``run`` rejects unsupported fixes such as standalone
        ``NoseHoover``.
        """
~~~~

**[578]** `python/src/atomiverse/md/__init__.py`

~~~~text
        ``NvtSllod`` restarts its strain clock when the driver is built
        again, and a chunked ``run`` builds again. The series is written
        from inside the single deform ``run``. ``direction`` is 0..5.
        Rows follow the LAMMPS ``dump`` step convention: the initial state
        (step 0, strain 0), then the state after every ``every``-th
        completed step; the ``step`` column counts completed steps.
        """
~~~~

**[579]** `python/src/atomiverse/md/__init__.py`

~~~~text
        Recorders bind at ``end_of_step`` and own their stride gate. They
        follow the LAMMPS ``dump``/``thermo`` step convention: a record's
        ``step`` is the number of completed MD steps and it holds the state
        after exactly that many steps (``time = step · dt``). A run of ``n``
        steps at cadence ``k`` records the initial state and the states
        after steps ``k, 2k, …`` up to and including ``n`` (``0, k, …, n``
        when ``k`` divides ``n``); a step is never recorded twice.
~~~~

**[580]** `python/src/atomiverse/recorder.py`

~~~~text
All recorders follow the LAMMPS ``dump``/``thermo`` step convention: a
record's ``step`` is the number of completed MD steps and holds the state
after exactly that many steps (``time = step · dt``). A run of ``n`` steps
at cadence ``k`` records the initial state (step 0) and the states after
steps ``k, 2k, …`` up to and including ``n``; ``Thermo`` also prints the
last step of every run. A step is never recorded twice, so continued CUDA
``run()`` calls on one frame extend one step axis (``run(f, 4); run(f, 4)``
at ``every=2`` records steps 0, 2, 4, 6, 8).
~~~~

**[581]** `python/src/bindings/bind_cuda.cu`

~~~~text
NoseHooverNH (LAMMPS FixNH: `fix npt`, or `fix nph` with tau_T = 0): integrator, optional thermostat and barostat in one Trotter step; replaces VelocityVerlet.
~~~~

**[582]** `python/src/bindings/bind_md.cpp`

~~~~text
LAMMPS FixNH with a barostat: `fix npt` (tau_T > 0) or `fix nph` (tau_T = 0, no atom thermostat).
~~~~

**[583]** `python/src/bindings/bind_potentials.cpp`

~~~~text
Per-type form: a list of LJTypeCoeff rows (types are the frame's force-field type, molpy atoms.type_id) and the global cutoff [length]. Unlisted pairs mix Lorentz-Berthelot (geometric epsilon, arithmetic sigma and cutoff, LAMMPS init_one); a type with no diagonal row has no LJ site. With energy_shift (default on) every pair is shifted at its own cutoff.
~~~~

**[584]** `python/src/bindings/bind_potentials.cpp`

~~~~text
Construct from LJTypeCoeff rows, the Ewald alpha [1/length] and the Coulomb (and global LJ) cutoff [length]. Unlisted pairs mix Lorentz-Berthelot with arithmetic cutoffs (LAMMPS init_one).
~~~~

**[585]** `python/src/bindings/bind_potentials.cpp`

~~~~text
LAMMPS `kspace_style pppm <accuracy>` for this frame: alpha and mesh from the relative RMS force accuracy, the real-space Coulomb cutoff, the cell and the charges (PPPM::init: set_grid_global + adjust_gewald). two_charge and qqrd2e come from `units`, the LAMMPS style of the run that will use the result (pass the driver's units_style; None takes atomiverse.units_style(), the style a driver built without units= adopts). The mesh counts stay fixed after this call. A later cell change rebuilds the Green's function only (PPPM::setup), and does not call set_grid_global. `alpha` / `mesh` fix one of them (kspace_modify gewald / mesh). Install CoulLong(p.alpha, cutoff) with the result; the same parameters run on CPU and CUDA.
~~~~

**[586]** `src/cpu/dynamics/deform.cpp`

~~~~text
Ghost rows must track the box transform too. Without this, force
evaluators between this deform call and the next skin-gated
CommBrick see owner→ghost separations corrupted by
`(scale-1)*pos` on the deformed axis (mirrors the NPT case;
LAMMPS `fix deform`'s `remap` also operates on nlocal+nghost).
Velocity drift is intentionally omitted — the owner rank applies
it; the next forward halo propagates the result.
~~~~

**[587]** `src/cpu/dynamics/fix_wall_lj1043.cpp`

~~~~text
Lowest owned index found on or behind the wall; `n` means "none". A throw
cannot leave an OpenMP region, so the condition is collected with a `min`
reduction (LAMMPS's `onflag` shape) and raised after the loop. `min` makes
the reported atom independent of the thread count.
~~~~

**[588]** `src/cpu/dynamics/piston_electrode.cpp`

~~~~text
Instantaneous pressure from atom forces only (external load is the target).
Reported in the run's pressure unit (LAMMPS: × nktv2p).
~~~~

**[589]** `src/cpu/longrange/pppm.cpp`

~~~~text
Owned cells: LAMMPS Grid3d::partition_grid with shift_grid = 0.5 —
grid point i belongs to the rank whose fractional slab holds i + 0.5.
Uniform spatial cuts only (require_supported_mesh_partition), so the
slab of coordinate c is [c/p, (c+1)/p).
~~~~

**[590]** `src/cpu/neighbor/cell_list.cpp`

~~~~text
CRITICAL: the local window is a slice of the GLOBAL bin lattice —
the cell size comes from the global box edge and the origin snaps
to an integer multiple of it (LAMMPS Neighbor::setup_bins does the
same). The owner-ghost Newton dedup in refresh_half classifies a
pair as home-cell (tag tie-break on both ranks) or forward-cell
(exactly one rank scans it) from CELL INDices; that classification
is only rank-symmetric when cell boundaries coincide across ranks.
A free-floating origin (sublo - cutoff_skin, not lattice-aligned)
lets the same boundary pair land home-cell on one rank and
forward-cell on the other → double-counted or dropped pair forces
(measured: +2.5% step-1 pressure error on the 8-rank NPT gate).
Compute the global bin FIRST and subtract an integer window offset.
Subtracting a rank-dependent floating origin before division can round
an exact boundary into different bins on the owner and ghost ranks.
This follows LAMMPS NBin::coord2bin's global-to-local indexing.
~~~~

**[591]** `src/cpu/neighbor/cell_list.cpp`

~~~~text
The NPT barostat (or Deform) may have rescaled the box since the
cell grid was last sized. `compute_grid()` derives the per-axis
cell counts (`ncx_/ncy_/ncz_`) and cell sizes (`csx_/csy_/csz_`)
from the current box edge; the stencil depends on the cell
counts. If we re-bin into a grid sized for the *old* box, atoms
past the stale grid extent get their cell index clamped into the
boundary row (`bin_atoms` clamps to `[0, ncx_-1]`), so real
neighbour pairs land in cells the stale stencil never visits and
are silently dropped — the pair virial then decays toward zero
and an NPT run inflates without bound (see
tests/cpu/md/test_lammps_npt_parity.cpp). Resize the grid
whenever the box edge has moved since the last build — and, for the
subdomain-local multi-rank grid, whenever this rank's sublo/subhi
moved (RCB rebalance, or NPT rescale propagated through
compute_sublo_subhi).
~~~~

**[592]** `src/cpu/neighbor/cell_list.cpp`

~~~~text
Ghost ownership follows LAMMPS Newton-on, independent of rank count.
~~~~

**[593]** `src/cpu/potentials/pair_zbl.cpp`

~~~~text
LAMMPS stable_22Jul2025 pair_zbl.cpp (set_coeff, compute) and pair_zbl_const.h.
~~~~

**[594]** `src/cuda/driver/driver.cu`

~~~~text
LAMMPS Integrate::ev_set: a quantity is evaluated on a step when some
consumer's cadence falls on it; the reported final step always evaluates
the energy, and the virial when anyone uses it.
~~~~

**[595]** `src/cuda/potentials/pair_born.cu`

~~~~text
@file cuda/potentials/pair_born.cu
@brief CUDA PairBorn — per-type Born–Mayer–Huggins on the cluster-tile
       engine (`internal/cluster_tile.cuh`, term `tile::TypedBorn`), with
       the LAMMPS `pair_modify tail` correction and the curvature walk
       of the configurational temperature. Mirrors `cpu::PairBorn`.
~~~~

### PySCF, further remarks

**[596]** `include/atomiverse/cpu/gpw/mp2.h`

~~~~text
Spin-component channels `e_corr_os` / `e_corr_ss` are the **unscaled**
opposite-spin and same-spin pieces of the doubles sum (same convention as
molecular `cpu::scf::MP2Result` / PySCF). The reported `e_corr` applies the
optional Grimme scales from the method members `mp2_os_scale` /
`mp2_ss_scale` (defaults 1.0 recover plain MP2).
~~~~

**[597]** `include/atomiverse/cpu/scf/adc.h`

~~~~text
User path: `ADC<RHF>{mf}.adc2` / `adc2x` / `ip_adc2` /
`cvs_ip_adc2` / `ea_adc2` after
`mf.run` (not a member of `RHF`). Mirrors `pyscf.adc.ADC(mf)`:
EE is `method_type='ee'` (`adc(2)` or `adc(2)-x`); IP and EA are
`method_type='ip'` / `'ea'`.
~~~~

**[598]** `include/atomiverse/cpu/scf/bse.h`

~~~~text
User path: `BSE<RHF>{mf}.run(n_states, tda)` after `mf.run` (not a member
of `RHF`). Spectral G0W0 quasiparticle poles replace the mean-field
orbital energies in the ph/hp Casida matrices; the particle–hole
attraction is the **static direct-RPA** screened Coulomb \(W\) (exact
4-centre form, no density fitting). Matches the PySCF
`pyscf.gw.bse.BSE` working equations (Hillenbrand, Li & Zhu, JCP 162,
174117 (2025); J. Comput. Chem. 38, 383 (2017)) evaluated with
frequency-exact G0W0 poles (`G0W0<RHF>::run` / `gw.gw_exact.GWExact`) and
non-DF ERIs.
~~~~

**[599]** `include/atomiverse/cpu/scf/bse.h`

~~~~text
Not a method of `RHF` or `MeanFieldMethod`. Call `mf.run` first.
Instantiated for `RHF`. Mirrors `pyscf.gw.bse.BSE`.
@tparam Method Concrete mean-field type.
~~~~

**[600]** `include/atomiverse/cpu/scf/cisd.h`

~~~~text
User path: `CISD<RHF>{mf}.run(n_states)` after `mf.run`
(not a member of `RHF`). Head-Gordon, Rico, Oumi & Lee, Chem. Phys.
Lett. **219**, 21 (1994), DOI 10.1016/0009-2614(94)00070-0 —
spin-orbital second-order doubles correction on a CIS zeroth-order
root (size-consistent, O(N⁵) per state). PySCF has no CIS(D) class;
`pyscf.ci.cisd.CISD` is ground-state CI and is not this type.
~~~~

**[601]** `include/atomiverse/cpu/scf/dhf.h`

~~~~text
`run(Frame&)` overwrites `kEnergy` [eV]. `energy()` returns Hartree.
Analytic nuclear gradients are not this product — `forces` throws
`dhf_nuclear_forces` (`pyscf.grad.dhf` is outside this product).
~~~~

**[602]** `include/atomiverse/cpu/scf/g0w0.h`

~~~~text
User path: `G0W0<RHF>{mf}.run()` after `mf.run` (not a member of
`RHF`). Spectral (frequency-exact) G0W0 with direct-RPA (dRPA)
screening of W — `pyscf.gw.gw_exact.GWExact(mf).kernel`, which builds
`tdscf.dRPA` inside the kernel when no TD object was supplied. HF
reference (the `xc='hf'` density `GWExact` requires). Quasiparticle
equation solved orbit-by-orbit (nonlinear secant iteration, not linearized).
~~~~

**[603]** `include/atomiverse/cpu/scf/g0w0.h`

~~~~text
Mirrors `pyscf.gw.gw_exact.GWExact`. `run` is `kernel`: dRPA screening
is built inside the call (`GWExact.kernel` constructs `tdscf.dRPA` when
`tdmf` is None). Not a method of `RHF` or `MeanFieldMethod`. Call
`mf.run` first.
@tparam Method Concrete mean-field type. Instantiated for `RHF`.
~~~~

**[604]** `include/atomiverse/cpu/scf/gf2.h`

~~~~text
Not a method of `RHF` or `MeanFieldMethod`. Call `mf.run` first.
Instantiated for `RHF`. Mirrors one-shot PySCF `agf2.RAGF2`.
@tparam Method Concrete mean-field type.
~~~~

**[605]** `include/atomiverse/cpu/scf/internal/cart2sph.h`

~~~~text
  - `matrix(l)` — the PySCF/libcint convention coefficients, identical to
    `pyscf.gto.mole.cart2sph(l, normalized='sp')`: s/p are identities,
    d/f carry the real-Y_lm normalization. These are the community-standard
    constants (real solid harmonics in the m = −l..+l ordering of libcint;
    Schlegel & Frisch, Int. J. Quantum Chem. 54, 83 (1995), DOI
    10.1002/qua.560540202; Helgaker–Jørgensen–Olsen ch. 6) and are pinned
    to 1e-12 by tests/cpu/scf/test_cart2sph.cpp.
~~~~

**[606]** `include/atomiverse/cpu/scf/internal/cart2sph.h`

~~~~text
@brief PySCF-convention coefficients, (l+1)(l+2)/2 × (2l+1).
@param l Angular momentum (0..4); throws std::out_of_range above.
@return Coefficient matrix identical to
        `pyscf.gto.mole.cart2sph(l, normalized='sp')` [dimensionless].
~~~~

**[607]** `include/atomiverse/cpu/scf/internal/cartesian_shell_pack.h`

~~~~text
Setup only: exponents, raw contraction coefficients, and AO maps. No
integrals. Device Hermite tiles evaluate shells through g.
PySCF `scf.hf.get_jk` / `scf.hf.get_veff` consume
Cartesian `int2e` (`pyscf.scf._vhf.direct` with `intor='int2e_cart'`).
Spherical bases then apply the same CartToSph sandwich as the CPU pack.
~~~~

**[608]** `include/atomiverse/cpu/scf/internal/integral_derivatives.h`

~~~~text
Layout matches `IntegralDerivPack::dV`: [n_atoms, 3, n_basis, n_basis]
in the working AO basis. A spherical pack is sandwiched with the stored
`c2s`, the same transform the undifferentiated W received. This is the
symmetrized `w1cc` block of `pyscf.x2c.sfx2c1e_grad._gen_h1_s1`
(`int1e_ippnucp` bra derivative plus the per-nucleus `int1e_ipprinvp`
operator derivative).
~~~~

**[609]** `include/atomiverse/cpu/scf/internal/minao.h`

~~~~text
Mirrors `pyscf.scf.hf.init_guess_by_minao`: projects atomic fragment
densities given in an ANO-derived minimal basis onto the target AO basis
via cross-overlap integrals. The direct solve assumes full target rank.
Real centers H through Cl have data. Ghosts contribute target AOs only.
Callers select Hcore for unsupported packs.
~~~~

**[610]** `include/atomiverse/cpu/scf/internal/mp2_pack.h`

~~~~text
@brief Closed-shell canonical MP2 energy from a converged reference.
@param ints     Integral pack with the ERI tensor or shells for a dense fallback.
@param det      Converged closed-shell reference determinant (MO
                coefficients, orbital energies, electron counts).
@param e_scf_ha Converged SCF total energy [Hartree] (reported as the
                reference part of `MP2Result::e_tot`).
@param n_frozen Number of lowest occupied spatial MOs excluded from the
                correlation sum (frozen core). 0 = all occupied correlated.
                Matches PySCF `mp.MP2(mf, frozen=n_frozen)`.
@param os_scale Opposite-spin scale \(c_{\mathrm{OS}}\) (1 = plain MP2;
                1.2 = SCS-MP2). Dimensionless.
@param ss_scale Same-spin scale \(c_{\mathrm{SS}}\) (1 = plain MP2;
                1/3 = SCS-MP2). Dimensionless.
@param cached_jk Optional RHF or RKS cache for the same geometry and AO basis.
@return MP2 correlation and total energies [Hartree]; unscaled OS/SS on
        `e_corr_os` / `e_corr_ss`.
~~~~

**[611]** `include/atomiverse/cpu/scf/internal/pcm.h`

~~~~text
@brief Bondi van der Waals radius [Å] (Bondi, J. Phys. Chem. 68, 441
       (1964)), with the common PCM **modified Bondi** hydrogen radius
       of 1.1 Å (PySCF / Q-Chem). Unsupported Z throws — no fallback.
@param Z Atomic number (dimensionless).
@return Radius [Å].
@throws std::invalid_argument when Z is outside the table.
~~~~

**[612]** `include/atomiverse/cpu/scf/internal/pcm.h`

~~~~text
@brief Build the cavity from nuclear geometry and solvent parameters.
@param atoms         Nuclei (Z, positions [Bohr]).
@param eps           Solvent dielectric constant ε (dimensionless);
                     must be > 0 when the model is active.
@param radii_scale   Multiplier on Bondi radii (dimensionless;
                     default 1.2, Q-Chem / PySCF convention).
@param x             Dielectric scaling in f(ε)=(ε−1)/(ε+x) for
                     conductor models (0 → C-PCM, 0.5 → COSMO).
                     Ignored for `SolventModel::IEFPCM`.
@param lebedev_n     Lebedev points per sphere before bury-delete
                     (default 302, algebraic degree 29).
@param model         Continuum model (default C-PCM).
@throws std::invalid_argument on empty atoms, non-positive ε, unknown
        Lebedev order, or unsupported element.
~~~~

**[613]** `include/atomiverse/cpu/scf/krhf.h`

~~~~text
@brief Mesh charge [e]. Total electrons = nk ΣZ − charge;
       the k-mesh total follows PySCF `tot_electrons(nk)`.
~~~~

**[614]** `include/atomiverse/cpu/scf/mean_field_method.h`

~~~~text
Combining x2c with an ECP-carrying atom throws at run(): relativistic
ECPs already bake scalar relativity into their parameterization, so
stacking x2c on top would double-count it (per-element gate).
Analytic forces replace Tr[P·(dT+dV)] by Tr[P·dh^X2C]
(`pyscf.x2c.sfx2c1e_grad`, contracted basis). Property operators
are not picture-change transformed. Car–Parrinello with x2c throws.
~~~~

**[615]** `include/atomiverse/cpu/scf/mp2.h`

~~~~text
Spin-component channels `e_corr_os` / `e_corr_ss` are the **unscaled**
opposite-spin and same-spin pieces of the doubles sum (PySCF
`e_corr_os` / `e_corr_ss`).  The reported `e_corr` applies optional
Grimme scales from the method members `os_scale` / `ss_scale`:
~~~~

**[616]** `include/atomiverse/cpu/scf/mp3.h`

~~~~text
The reported correlation energy is the sum of the second- and third-order
Møller–Plesset corrections:
\f[
  E_{\mathrm{corr}}^{\mathrm{MP3}} = E^{(2)} + E^{(3)}.
\f]
Matches the spin-orbital / Szabo–Ostlund diagram sum used by Psi4
(`energy('mp3')`) and the Psi4NumPy reference (spatial reduction of the
same diagrams). PySCF 2.x does not ship `mp.MP3`; the offline pin rebuilds
the same formula on PySCF RHF orbitals + MO ERIs.
~~~~

**[617]** `include/atomiverse/cpu/scf/nuclear_hessian.h`

~~~~text
`pyscf.scf.cphf.solve` is a free function: the coupled-perturbed response
is not a method of `scf.hf.RHF`. `pyscf.hessian.rhf.hess_elec` is a
function of a Hessian object (`hessobj.base` is the mean field), not of
the SCF class. The finite-difference skeleton that RKS/UKS/ROHF share
follows that split: it differentiates a caller's forces and does not live
on `MeanFieldMethod`.
~~~~

**[618]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
Mirrors `pyscf.mp.mp2.MP2(mf)`: `frozen` and the Grimme OS/SS scales are
parameters of this object (`kernel` → `run`). Closed-shell `RHF`/`RKS` →
RMP2 or RI-MP2; `UHF` → UMP2; `ROHF` → ROMP2. `forces` is the nuclear
gradient of E_HF + E_corr (PySCF `nuc_grad_method().kernel()`).
@tparam Method Concrete mean-field type (`RHF`, `UHF`, `ROHF`, `RKS`, …).
~~~~

**[619]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Closed-shell MP3. Mirrors a post-HF object on an RHF reference
       (PySCF 2.x has no `mp.MP3`; the energy kernel is unchanged).
~~~~

**[620]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Tiny full CI on an RHF reference (`pyscf.fci.FCI(mf)` shape).
~~~~

**[621]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Closed-shell CASCI. Mirrors `pyscf.mcscf.CASCI(mf, ncas, nelecas)`.
~~~~

**[622]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Closed-shell CASSCF. Mirrors `pyscf.mcscf.CASSCF(mf, ncas, nelecas)`.
~~~~

**[623]** `include/atomiverse/cpu/scf/post_hf.h`

~~~~text
@brief Singlet EOM-CC2. Mirrors PySCF `cc.RCCSD` with `cc2=True`
       followed by `eomee_ccsd_singlet`. Not a member of `RHF`.
@param frame Geometry [Å]. Drives a fresh SCF, then CC2, then EOM.
@param n_states Number of lowest singlet roots (≥ 1).
@return Singlet ω [eV] plus CC2 energetics [Hartree].
@throws std::invalid_argument on a non-restricted reference, a
        non-converged SCF or CC2, or n_states out of range.
~~~~

**[624]** `include/atomiverse/cpu/scf/response.h`

~~~~text
Mirrors `pyscf.hessian.rhf.Hessian(mf).kernel` and
`pyscf.hessian.uhf.Hessian(mf).kernel`: `run` drives a fresh SCF.
RHF and UHF solve nuclear CPHF (`pyscf.scf.cphf.solve` is not an SCF
method). RKS, UKS, and ROHF differentiate analytic `forces` with
`central_difference_nuclear_hessian` — PySCF has no `hessian.ROHF`, and
the KS closed form is not this path.
For `MP2<RHF>`, central differences of all-electron Cartesian MP2
forces use a fresh vacuum reference at each displacement (±1e-4 Bohr).
Active continuum solvation is rejected before the reference SCF.
The bound method retains the undisplaced solution and publishes its
correlated energy in Frame units. No mass weighting is applied.
@tparam Method `RHF`, `UHF`, `RKS`, `UKS`, `ROHF`, or `MP2<RHF>`.
~~~~

**[625]** `include/atomiverse/cpu/scf/response.h`

~~~~text
Internal = RHF→RHF (singlet channel of the orbital Hessian); external =
RHF→UHF spin-symmetry breaking (triplet channel). The solution is stable
in a channel iff the lowest eigenvalue of that channel's (A + B) block is
non-negative. Produced by `Stability<RHF>::run`, the twin of
`pyscf.scf.stability.rhf_stability` — not a member of `RHF`.
~~~~

**[626]** `include/atomiverse/cpu/scf/response.h`

~~~~text
Mirrors `pyscf.scf.stability.rhf_stability(mf)`: call `mf.run` first,
then `run`. Not a method of `RHF` or `MeanFieldMethod`.
@tparam Method Concrete mean-field type. Instantiated for `RHF`.
~~~~

**[627]** `include/atomiverse/cpu/scf/rohf.h`

~~~~text
Not yet supported for ROHF (throws, no fallback): `soscf` and
`level_shift`. Analytic nuclear forces (`forces`) are on this method.
The nuclear Hessian is `Hessian<ROHF>` (finite difference of those
forces), not a member — PySCF has no `hessian.ROHF`.
~~~~

**[628]** `include/atomiverse/cpu/scf/roks.h`

~~~~text
Analytic nuclear forces are supported (`forces()`): ROHF-style
energy-weighted density W = O_a F_a O_a + O_b F_b O_b on the KS spin
Focks, plus the unrestricted KS J/K and XC grid gradient path (PySCF
`dft.ROKS.nuc_grad_method`). Not yet supported (throws, no fallback):
`mp2()`, `fci()`, `soscf`, `level_shift`, density fitting.
~~~~

**[629]** `include/atomiverse/cpu/scf/rpa.h`

~~~~text
Not a method of `RHF` or `MeanFieldMethod`. Call `mf.run` first.
Instantiated for `RHF`. Mirrors PySCF `gw.rpa.RPA` in the non-DF limit.
@tparam Method Concrete mean-field type.
~~~~

**[630]** `include/atomiverse/cpu/scf/solvent.h`

~~~~text
`pyscf.df.df_jk.density_fit(mf)` is the same kind of wrapper for the JK
build. Density fitting stays an SCF Fock selector (`MeanFieldMethod::ri`),
not a post-HF type.
~~~~

**[631]** `include/atomiverse/cpu/scf/stages/density_stage.h`

~~~~text
@brief Construct the density stage from method flags and wired state.
@param restricted        True for closed-shell (α mirrors β).
@param is_hf             True for Hartree-Fock, false for Kohn-Sham.
                         Both evaluate energy at the incoming density.
@param damping           Fraction of the OLD density retained when DIIS
                         is inactive (PySCF convention), dimensionless.
@param C_alpha           α MO coefficients (read).
@param C_beta            β MO coefficients (read).
@param F_alpha           α Fock matrix, Hartree (read; HF energy only).
@param F_beta            β Fock matrix, Hartree (read; HF energy only).
@param Hcore             Core Hamiltonian, Hartree (read).
@param J                 Coulomb matrix, Hartree (read; KS energy only).
@param n_alpha           Occupied α orbital count (read).
@param n_beta            Occupied β orbital count (read).
@param n_basis           Basis dimension (read).
@param diis_active       True once DIIS is extrapolating (suppresses
                         damping) (read).
@param e_xc_grid         Grid XC energy, Hartree (read; KS energy only).
@param e_exact_exchange  Hybrid exact-exchange energy, Hartree (read;
                         KS energy only).
@param v_nuc             Nuclear-repulsion energy, Hartree (read).
@param P_alpha           α density: OLD in / NEW out (read then write).
@param P_beta            β density: OLD in / NEW out (read then write).
@param e_total           Total SCF energy, Hartree (write).
@param e_one             One-electron energy, Hartree (write).
@param e_coulomb         Coulomb (J) energy, Hartree (write).
@param generalized       True for the GHF spinor path: `C_alpha` is
                         the 2n×2n_mo spinor coefficient matrix,
                         `n_alpha` the total spinor occupation N,
                         `P_alpha` the 2n×2n spinor density, `Hcore`
                         the spinor core Hamiltonian h⊗1₂ [Hartree];
                         the energy is the single-channel
                         E = ½Tr[P(H+F)] + E_nn on the OLD density.
@param e_solvent         C-PCM free energy ΔG_el [Hartree] (read; 0
                         when solvent is off). Added to every energy
                         branch; for HF the half-trace of V_pcm on F
                         is subtracted first via `e_pcm_fock_half`.
@param e_pcm_fock_half   ½ Tr[V_pcm P_total] [Hartree] already inside
                         the HF ½ Tr[(H+F)P] formula (read; 0 off).
@param S                 AO overlap (dimensionless); used only when
                         `mom_style != Off` for projection scores.
@param mom_style         Maximum-overlap occupation selector (read).
@param mom_ref_C_alpha   Reference occupied α MO columns [n × n_α]
                         (read/write: updated each step under MOM).
@param mom_ref_C_beta    Reference occupied β MO columns [n × n_β].
~~~~

**[632]** `include/atomiverse/cpu/scf/stages/fock_stage.h`

~~~~text
@brief Construct the Fock stage from method parameters and wired state.
@param restricted   True for closed-shell (α mirrors β).
@param is_hf        True for Hartree-Fock; false for Kohn-Sham.
@param xc_type      Exchange-correlation functional (KS only).
@param grid_level   Named DFT integration-grid quality level (KS only).
@param n_radial     Radial grid points per atom (SG0 only).
@param n_angular    Angular grid points per atom (SG0 only).
@param hybrid_alpha_override Regression override for the exact-exchange
                    fraction; `< 0` uses the functional's own α_hf.
@param fixed_grid   Optional externally supplied XC grid (KS only; not
                    owned, must outlive this stage).
@param integrals    Non-owning view of method integral fields
                    (S / Hcore / ERI / shells / grid inputs).
@param P_alpha      α density (full closed-shell density when
                    restricted) (read).
@param P_beta       β density; alias of P_alpha when restricted (read).
@param F_alpha      α Fock matrix, Hartree (write).
@param F_beta       β Fock matrix, Hartree (write).
@param J            Coulomb matrix built from the total density,
                    Hartree (write).
@param e_xc_grid    Grid-integrated E_xc (KS only), Hartree (write).
@param e_exact_exchange Hybrid exact-exchange energy, Hartree (write).
@param int_n_alpha  Grid-integrated α electron count (KS only) (write).
@param int_n_beta   Grid-integrated β electron count (KS only) (write).
@param ri           Density-fitting mode (RI::None = exact ERIs,
                    bit-identical shipping path). Combining a
                    non-None mode with `generalized` throws — the
                    GHF spinor build uses exact J/K and has no RI wiring.
@param aux_basis    Auxiliary basis for the fit (ignored when
                    `ri == RI::None`).
@param generalized  True for the GHF spinor build: `P_alpha` then
                    carries the 2n×2n spinor density and `F_alpha`
                    receives the 2n×2n spinor Fock
                    F^{σσ'} = δ_{σσ'}(h + J[P^αα+P^ββ]) − K[P^{σσ'}]
                    [Hartree], contracted per n×n spin block from the
                    automatic exact J/K engine (HF only).
@param pcm          Optional non-owning C-PCM workspace (null = off).
                    When set, each fock iteration updates the reaction
                    field from the total density and adds V_pcm to both
                    spin Focks.
@param e_solvent    Electrostatic free energy ΔG_el = ½ q·V [Hartree]
                    (write; 0 when pcm is null).
@param e_pcm_fock_half Half-trace ½ Tr[V_pcm P_total] [Hartree] already
                    folded into the HF energy ½ Tr[(H+F)P] when V_pcm
                    sits on F — DensityStage subtracts it and adds
                    `e_solvent` so the free-energy convention matches
                    PySCF (write; 0 when pcm is null).
@param coulomb      J-matrix algorithm (`Coulomb::Direct` default).
                    `Coulomb::CFMM` with `ri != RI::None` throws.
@param cfmm_order   Multipole truncation order p for CFMM [dimensionless].
@param cfmm_threshold Extent threshold ε_thr for CFMM (dimensionless).
~~~~

**[633]** `include/atomiverse/cpu/scf/tdhf.h`

~~~~text
User path: `TDA<RHF>{mf}.run` and `TDHF<RHF>{mf}.run` after `mf.run`
(`pyscf.tdscf.rhf.TDA` / `TDHF`). Neither is a member of `RHF`.
KS linear response is `TDA<RKS>` / `TDDFT<RKS>` / `TDA<UKS>` /
`TDDFT<UKS>` (`pyscf.tdscf.rks` / `uks`). Spin-flip is `SfTDA<UHF>` /
`SfTDHF<UHF>`. The eigenproblem machinery is private
(`internal::TDHFPack` over the link-08 `internal::OrbitalHessian` A/B
kernel) and is not part of this header.
~~~~

**[634]** `include/atomiverse/cpu/scf/tdhf.h`

~~~~text
Mirrors `pyscf.tdscf.rhf.TDA(mf)`: `run` is `kernel`. Call `mf.run`
first. Not a method of `RHF` or `MeanFieldMethod`. RKS / UKS use the
same type with their own kernel (`TDA<RKS>` / `TDA<UKS>`).
@tparam Method Concrete mean-field type. Instantiated for `RHF`.
~~~~

**[635]** `include/atomiverse/cpu/scf/tdhf.h`

~~~~text
Mirrors `pyscf.tdscf.rhf.TDHF(mf).kernel`. Call `mf.run` first. Not a
method of `RHF`. An unstable (A+B) block throws (`pyscf.scf.cphf` is
not involved; the check is `pyscf.scf.stability` on that channel).
@tparam Method Concrete mean-field type. Instantiated for `RHF`.
~~~~

**[636]** `include/atomiverse/cpu/scf/tdhf.h`

~~~~text
Mirrors `pyscf.tdscf.rks.TDDFT` / `pyscf.tdscf.uks.TDDFT`. Not a method
of `RKS` or `UKS`. Call `mf.run` first. Instantiated for `RKS` and `UKS`.
@tparam Method Concrete mean-field type.
~~~~

**[637]** `include/atomiverse/cpu/scf/tdhf.h`

~~~~text
Not `pyscf.tdscf.uhf.TDA` (that kernel is spin-conserving) and not a
method of `UHF`. Shao, Head-Gordon & Krylov, J. Chem. Phys. 118, 4807
(2003). Call `mf.run` first.
@tparam Method Concrete mean-field type. Instantiated for `UHF`.
~~~~

**[638]** `include/atomiverse/cpu/vibration/thermochem.h`

~~~~text
All thermodynamic quantities are reported in Hartree (Eh) and Eh/K,
consistent with PySCF `thermo()`. The acceptance compares the
electronic-energy-independent thermal Gibbs correction `G_tot - E0`,
so the component reports U/H/G with the electronic energy set to
zero — `g_thermal` is exactly that correction.
~~~~

**[639]** `include/atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh`

~~~~text
Not this type: `pyscf.scf.dhf` (Dirac), `pyscf.pbc.scf.khf` (k-point),
`pyscf.x2c.sfx2c1e_grad` (x2c-1e forces), `pyscf.df.df_jk.density_fit`
(RI JK selector), `pyscf.hessian.rhf.Hessian` (CPHF; `Hessian<UHF>`).
~~~~

**[640]** `python/src/bindings/bind_vib.cpp`

~~~~text
Units: frequencies [cm^-1]; Hessian [eV/A^2]; energies [Hartree]; entropies [Hartree/K]. The energies are Hartree because the thermochemistry is a faithful port of PySCF's `thermo()`, which reports in atomic units; 1 Hartree = 27.211386 eV.
~~~~

**[641]** `src/cpu/scf/adc.cpp`

~~~~text
Formulas follow PySCF `pyscf.adc.radc_ee` (get_imds / matvec for
`method='adc(2)'` and `method='adc(2)-x'`) and `radc_amplitudes`
first-order doubles t2: t_ij^ab = (ia|bj) / (ε_i + ε_j − ε_a − ε_b).
Non-symmetric Davidson on the singles+doubles ISR matrix.
~~~~

**[642]** `src/cpu/scf/bse.cpp`

~~~~text
Builds the singlet Casida A/B matrices with G0W0 quasiparticle energy
differences and the static direct-RPA screened interaction W from the
exact MO ERI tensor (no density fitting). Full BSE uses the Hermitian
RPA reduction of tdhf.cpp / g0w0.cpp; TDA diagonalizes A alone.
Working equations: PySCF `pyscf.gw.bse` (Hillenbrand, Li & Zhu 2025).
~~~~

**[643]** `src/cpu/scf/eom_ee_ccsd.cpp`

~~~~text
Intermediates follow PySCF `cc.gintermediates` (Gauss & Stanton 1995 Table
III, EOM section (b)); the right-hand σ equations are Wang, Tu & Wang,
JCTC 10, 5567 (2014) Eqs. (9)–(10) as implemented in `eom_gccsd.eeccsd_matvec`.
Packed s4 vector basis: r1 + tril(i>j)×tril(a>b) r2. Singlet roots are
selected by α↔β symmetry of the R1 block (closed-shell reference).
~~~~

**[644]** `src/cpu/scf/g0w0.cpp`

~~~~text
Screening is direct RPA (dRPA): Casida A/B with α_hf = 0 (Coulomb-only
coupling). Transition densities ρ_s,pq = Σ_ia √2 (X+Y)_ia^s (ia|pq) follow
the PySCF `gw.gw_exact` convention (ATV RPA norms XᵀX−YᵀY = 1 ⇒ factor √2
replaces PySCF's 2× on a ½-normed closed-shell amplitude). Diagonal
self-energy Σ_c(ω) is the spectral sum over RPA poles; the QP equation
  ω = ε_p + Re Σ_c(ω) + v_x,p − v_mf,p
is solved by secant iteration (for pure HF, v_x − v_mf cancels to ~0).
~~~~

**[645]** `src/cpu/scf/grid.cpp`

~~~~text
Radii for Z = 1..86 (H through Rn). Values for Z = 1..36 match PySCF's
`pyscf.dft.radi.BRAGG_RADII` table (used by PySCF's default Mura-Knowles
radial grid). For Z = 37..86 we fall back to Slater (1964) crystal radii
converted from Angstrom.
~~~~

**[646]** `src/cpu/scf/internal/complex_ghf.cpp`

~~~~text
i σx, i σy, i σz, I — pyscf.x2c.x2c._sigma_dot.
~~~~

**[647]** `src/cpu/scf/internal/density_fitting.cpp`

~~~~text
── Spherical transform per aux block, self-normalized in the aux
   Cartesian overlap metric (mirrors internal::IntegralWorkspace::c2s: the engine
   primitive-normalizes but does not unit-normalize contractions).
   def2-universal-jkfit is a spherical basis family — fitting in
   the raw Cartesian aux span would span extra lower-l functions
   and NOT reproduce PySCF's numbers (see density_fitting.h).
~~~~

**[648]** `src/cpu/scf/internal/dhf.cpp`

~~~~text
@file cpu/scf/internal/dhf.cpp
@brief Dirac–Hartree–Fock (pyscf.scf.dhf) for l ≤ 1.
~~~~

**[649]** `src/cpu/scf/internal/gradient.cpp`

~~~~text
grad(A,d) = Tr[P · dH] − Tr[W · dS] + dV_nuc.
dH is dT+dV, or dh^X2C when `d_hcore` is set (x2c-1e). One
contraction — the relativistic core replaces dT+dV, it is not
added on top (pyscf.grad.rhf.grad_elec + sfx2c1e_grad).
~~~~

**[650]** `src/cpu/scf/internal/gradient.cpp`

~~~~text
ROKS (RestrictedOpen + KS) is supported: same ROHF W construction with
KS spin Focks (F_σ = H + J + Vxc_σ ± hybrid K), plus the KS XC grid
gradient below. PySCF: dft.roks.Gradients → uks_grad.grad_elec +
rohf.make_rdm1e on the KS spin Fock pair.
~~~~

**[651]** `src/cpu/scf/internal/kpoint_hf.cpp`

~~~~text
pyscf.pbc.gto.cell._estimate_rcut
~~~~

**[652]** `src/cpu/scf/internal/kpoint_hf.cpp`

~~~~text
pyscf.pbc.gto.cell._estimate_ke_cutoff, omega = 0.
~~~~

**[653]** `src/cpu/scf/internal/kpoint_hf.cpp`

~~~~text
pyscf.pbc.tools.pbc.get_coulG, dimension 3, exxdiv 'ewald' or None.
~~~~

**[654]** `src/cpu/scf/internal/minao.cpp`

~~~~text
Algorithm (full-rank pyscf.scf.hf.init_guess_by_minao):
  1. For each atom, emit the MINAO basis shells at that atom's center.
     Each contraction is renormalized so <phi|phi>=1 in the target
     conventions (physical-normalization primitives).
  2. Compute cross-overlap S_cross[i, j] = <target_i | minao_j>.
  3. Solve the square projection:
       mo = solve(S_target, S_cross)
     (S_target is square [n_t, n_t], S_cross is [n_t, n_m]).
     Equivalent to PySCF's metric projection when no directions are dropped.
  4. Assemble density:
       P = mo * diag(occ) * mo^T
     where occ is the per-atom fractional-occupation vector appended
     in AO order.
~~~~

**[655]** `src/cpu/scf/internal/mp2_gradient.cpp`

~~~~text
Algorithm mirrors pyscf.grad.mp2.grad_elec (no frozen orbitals):
  T₂ → unrelaxed 1-RDM (doo,dvv) + non-separable 2-RDM
  I-matrix + L_vo Lagrangian → Z-vector on ¹(A+B)
  contract relaxed densities with skeleton integral derivatives.
~~~~

**[656]** `src/cpu/scf/internal/mp2_gradient.cpp`

~~~~text
First-index dERI loop (int2e_ip1 analogue): non-separable 2-RDM
contribution + PySCF-style vhf1 = G-like skeleton from P_HF.
vhf1[A,d] is n×n, built exactly as pyscf.grad.mp2 (both index blocks).
~~~~

**[657]** `src/cpu/scf/internal/pcm.cpp`

~~~~text
Classical Bondi (J. Phys. Chem. 68, 441 (1964)) with the common PCM
"modified Bondi" hydrogen radius of 1.1 Å (PySCF / Q-Chem default;
classic Bondi H is 1.20 Å). Unsupported Z throws — no fallback.
~~~~

**[658]** `src/cpu/scf/nevpt2.cpp`

~~~~text
The eight SC perturber classes are:
  Sr, Si, Sij, Srs, Sir, Sijr, Srsi, Sijrs
(see PySCF `pyscf.mrpt.nevpt2`). Each class contracts ERIs with active-space
RDMs and Dyall denominators. When the inactive core and external virtual
spaces are both empty (full-valence CAS spanning all MOs), every class has
a vanishing index range and the PT2 correction is identically zero.
~~~~

**[659]** `src/cpu/scf/response.cpp`

~~~~text
@file cpu/scf/response.cpp
@brief CPHF nuclear Hessian and static polarizability. The kernels moved
       off `RHF`; the algebra is unchanged (`pyscf.hessian.rhf.Hessian`
       and electric-field `pyscf.scf.cphf.solve`).
~~~~

**[660]** `src/cpu/scf/response.cpp`

~~~~text
pyscf.hessian.uhf.Hessian.kernel: fresh UHF, then UCPHF.
~~~~

**[661]** `src/cpu/scf/tdhf.cpp`

~~~~text
@file cpu/scf/tdhf.cpp
@brief TDHFPack plus the response objects that are not mean-field
       methods: `TDA` (`pyscf.tdscf.rhf.TDA` / `rks.TDA` / `uks.TDA`),
       `TDHF` (`pyscf.tdscf.rhf.TDHF`), `TDDFT` (`rks.TDDFT` /
       `uks.TDDFT`), `SfTDA` / `SfTDHF`. @see internal/tdhf_pack.h, tdhf.h.
~~~~

**[662]** `src/cpu/scf/tdhf.cpp`

~~~~text
Casida TDA on the KS reference (Hirata & Head-Gordon 1999; Dreuw &
Head-Gordon 2005; pyscf.tdscf.rks.TDA):
Both channels additionally subtract β(ij|ab)μ for CAM-B3LYP.
  ¹A = δε + 2(ia|jb) − α_hf (ij|ab) + (ia|f_αα+f_αβ|jb)
  ³A = δε            − α_hf (ij|ab) + (ia|f_αα−f_αβ|jb)
~~~~

**[663]** `src/cpu/scf/tdhf.cpp`

~~~~text
Full Casida A/B with exact-exchange fraction α_hf and the adiabatic
kernel on both A and B (pyscf.tdscf.rks.TDDFT).
~~~~

**[664]** `src/cpu/scf/uhf.cpp`

~~~~text
@file cpu/scf/uhf.cpp
@brief UHF constructor defaults and occupation resolution. The nuclear
       Hessian is `Hessian<UHF>` (`pyscf.hessian.uhf.Hessian`). The
       shared driver loop lives in mean_field_method.cpp.
~~~~

**[665]** `src/cuda/scf/uhf_density.cu`

~~~~text
`pyscf.scf.uhf.make_rdm1`: P^σ = C_occ^σ (C_occ^σ)^T.
`pyscf.scf.uhf.energy_elec`: E = e1 + e2 + V_nuc with
e1 + e2 = ½ Σ_σ Tr[(H + F^σ) P^σ].
~~~~

### libcint, further remarks

**[666]** `src/cpu/scf/internal/nuclear_recurrence.h`

~~~~text
grad1.c g2=D_J(g0), g3=D_J(g2), evaluated lazily from the
shared g0 table, with exactly the source derivative operator twice.
~~~~

### CP2K, further remarks

**[667]** `include/atomiverse/core/dispersion/dftd3_parameters.h`

~~~~text
@file core/dispersion/dftd3_parameters.h
@brief Grimme DFT-D3 reference parameters, processed as CP2K's
       `qs_dispersion_*` does. All data is in-tree static tables
       (core/dispersion/dftd3_tables.h) — nothing is parsed at build, test
       or run time. Shared by GPW, molecular D3(BJ), DFTB/xTB and PW D3.
~~~~

**[668]** `include/atomiverse/core/dispersion/dftd3_parameters.h`

~~~~text
Three tables feed the D3 model (Grimme, Antony, Ehrlich, Krieg,
J. Chem. Phys. 132, 154104 (2010)):
  1. The tabulated, coordination-number-resolved reference C6 coefficients
     for the supported element set (same encoding as
     `qs_dispersion_d3::dftd3_c6_param`).
  2. The element covalent radii `rcov` (Pyykkö & Atsumi, Chem. Eur. J. 15,
     2009, 188; metals reduced 10%), pre-scaled by k2 = 4/3 and converted to
     Bohr — exactly the `dispersion_env%rcov = k2*rcov*bohr` of CP2K.
  3. The `r2r4` values (PBE0/def2-QZVP) post-processed to
     `sqrt(0.5*r2r4_raw*sqrt(Z))` so that C8 = 3*C6*r2r4_A*r2r4_B, and the
     packed lower-triangular `r0ab(za,zb)` cutoff-radius table [Bohr].
~~~~

**[669]** `include/atomiverse/cpu/gpw/gpw_solver.h`

~~~~text
@brief Monkhorst–Pack k mesh (CP2K `&KPOINTS SCHEME MONKHORST-PACK`
       convention: κ_d = (2r − N_d − 1)/(2N_d), so even N is a
       Γ-avoiding shifted mesh). `{1,1,1}` keeps the Γ-point path.
       The k-point path supports periodic RKS (`n_occ`) or collinear UKS (`n_alpha`/`n_beta`);
       multi-k Dudarev DFT+U (`plus_u`) is supported for SCF energy
       (DIIS and OT, RKS and UKS; with or without metallic smear).
       Multi-k RKS/UKS OT (`use_ot`) is product including all
       OT+DFT+U and OT+DFT+U+smear combos; Γ-UKS OT+DFT+U is
       product on the Γ path. Nonperiodic k-point calculations throw at `build()`.
~~~~

**[670]** `include/atomiverse/cpu/gpw/internal/kpoints.h`

~~~~text
Monkhorst-Pack follows CP2K `&KPOINTS SCHEME MONKHORST-PACK`:
κ_d = (2r − N_d − 1)/(2N_d), r = 1..N_d (even N ⇒ Γ-avoiding mesh, e.g.
N=2 → ±1/4). Optional time-reversal folding keeps one of each ±κ pair with
doubled weight (exact for RKS: the density uses only Re P_k).
~~~~

**[671]** `include/atomiverse/cpu/gpw/internal/multigrid.h`

~~~~text
@brief A UNIQUE cartesian primitive (α, center, Cartesian powers l) shared by
       every spherical basis function whose expansion contains it. Collocating
       the product between two of these once — then scattering to all (μ,ν)
       contributor pairs — removes the spherical→cartesian redundancy (the same
       monomial recurs across d_z²/d_x²-y², etc.) and the per-monomial window
       recompute. Mirrors CP2K's primitive-cartesian collocation.
~~~~

**[672]** `include/atomiverse/cpu/gpw/internal/multigrid.h`

~~~~text
@brief Build the geometry-fixed primitive-pair product list (the product-based
       density expansion), assigning each product to the coarsest grid level
       whose cutoff resolves its combined exponent p (mirrors `assign_levels`
       with the exponent = p). Periodic image pairs are expanded so the
       collocated density reproduces the Γ-point cross-image product.
@param mg The multigrid (levels finest-first).
@param basis Global contracted-Gaussian basis.
@param L Box lengths [Bohr].
@param rel_cutoff CP2K REL_CUTOFF [Ry] — exponent→level calibration.
@param eps Gaussian-tail screening tolerance (drops negligible product
       prefactors and bounds the per-product collocation window).
@param periodic When true, expand lattice images of both factors; false
       (isolated) uses the single in-box pair.
@param screen_orbitals Use primitive orbital radii and common density/potential windows.
@param mt_wrap_products Wrap home-pair support independently of image enumeration.
~~~~

**[673]** `include/atomiverse/cpu/semiempirical/dftb2.h`

~~~~text
- `sk_set = MioSketch`: full mio-1-1 H/C/N/O SK + repulsive
  (`basis_data/dftb_mio_sk_tables.h`; DFTB+ pins
  `regressions/semiempirical/{dftb2-dftbplus-energy-pin,h2o_dftb2_mio}/`).
  **Γ-point PBC** (`boundary = lattice`): lattice-summed H⁰/S and
  repulsive within the SK cutoffs, and an **Ewald-summed** γ — the 1/R
  half of the SCC kernel is only conditionally convergent, so truncating it
  at a sphere is not an approximation but a different (non-positive-definite)
  operator. Set `boundary = cluster` for an isolated molecule; a large box
  is **not** a substitute, because Ewald has no cutoff to hide behind.
  **k-mesh beyond Γ:** set
  `k_mesh = {n1,n2,n3}` (Monkhorst–Pack, CP2K/DFTB+ convention) for
  Bloch-phased complex \(H^0(\mathbf{k})\), \(S(\mathbf{k})\), and
  k-weighted SCC energy (`reg_dftb2-kpoints`). Default `{1,1,1}` keeps the
  real Γ solver (pin-safe). Multi-k also carries **analytic nuclear forces
  and cell stress** (restricted MioSketch): the Bloch-sum gradient contracts
  the image-resolved densities
  \(\tilde P(\mathbf T)=\sum_k w_k\,\mathrm{Re}[P(k)e^{-2\pi i\kappa\cdot n}]\)
  (and the energy-weighted \(\tilde W\)) with the same lattice-image walk
  the energy used, so \(F=-\nabla E\) of the sampled functional and
  \(\sigma\) is its pair virial (`reg_dftb2-multi-k-forces`). Collinear
  open-shell multi-k ships (`scc_energy_unrestricted_kmesh`,
  `dftb2-multi-k-open-shell`). **ThreeOb still throws** on `k_mesh≠{1,1,1}`
  (no lattice sum / no Bloch H0(k)/S(k) — `dftb2-threeob-periodic` then
  `dftb2-threeob-multi-k`).
  **Analytic** nuclear forces for closed shell **and** collinear open shell
  (HF + Pulay + SCC γ + repulsive; spin shifts on ∂S) use the **same
  lattice-image walk** as the energy — not min-image only — so
  \(F=-\nabla E\) under Γ-PBC (`reg_dftb2-periodic-forces`,
  `reg_dftb2-analytic-forces`, `reg_dftb2-spin-analytic-forces`). Both spin
  cases also offer an **analytic** intensive cell stress through `last_stress()`
  [eV/Å³], with extensive virial on `kStress` [eV] — the pair virial of those same image bond terms, spin-resolved
  over the α/β channels (`reg_dftb2-analytic-stress`,
  `reg_dftb2-spin-analytic-stress`). No strain-FD is left on the MioSketch
  product path.
- `sk_set = ThreeOb`: `basis_data/dftb_3ob_tables.h` 3ob-3-1 radial H/S +
  repulsive (Gaus et al., JCTC 2013; organic CHNO). Closed shell: **analytic**
  nuclear forces (same HF + Pulay + γ + repulsive assembly as MioSketch, on
  the Ha/Bohr 3ob tables; `reg_dftb2-analytic-forces-threeob`) **and** an
  analytic intensive cell stress through `last_stress()` [eV/Å³] — the pair virial of
  those same bond terms, same sign and Voigt order as the MioSketch path
  (`reg_dftb2-analytic-stress-threeob`). The 3ob path is a **molecular
  cluster** sum (no lattice images), so its virial is the isolated-molecule
  virial and the cell enters only through Ω. Spin / nonzero charge are not
  supported on the ThreeOb path.
~~~~

**[674]** `include/atomiverse/cuda/gpw/internal/product_collocate.cuh`

~~~~text
Mirrors the continuous product density that CPU `collint_collocate_product`
(CP2K collint) samples on `UniformGrid`:
  shape(r) = weight · (r−ra)^{la} (r−rb)^{lb} · exp(−p |r−pc|²)
Periodic orthorhombic cells use a **sphere-window** collocate matching CPU
`collocate_one` / collint wrap: evaluate at unwrapped r near the product
center, wrap the storage index (cuda-gpw-product-collocate-pbc). Device
kernels; non-periodic foothold still walks the full primary grid. Not a
full GPW SCF product: no multigrid, no P-scatter, no geometry batching.
~~~~

**[675]** `include/atomiverse/cuda/gpw/internal/product_integrate.cuh`

~~~~text
Transpose of product collocation. Mirrors the continuous product that CPU
`collint_integrate_product` (CP2K collint) contracts against a real-space
potential on `UniformGrid`:
  shape(r) = (r−ra)^{la} (r−rb)^{lb} · exp(−p |r−pc|²)
  acc_q    = Σ_g V_g · shape_q(r_g)
(no `DeviceProduct.weight`, no grid weight — matches collint; caller folds
k · w_cell later). Device kernels evaluate the formula at every grid point
(z-fast layout matching `cpu::gpw::UniformGrid::point`). Not a full GPW
SCF product: no multigrid, no P-scatter, no geometry batching.
~~~~

**[676]** `src/core/dispersion/dftd3_parameters.cpp`

~~~~text
@brief Decode a CP2K-encoded element index (Z + 1000*(ref-1)) -> (Z, ref).
Reference stride 1000, the encoding of `tables::kC6RefSupported`.
~~~~

**[677]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
@brief One stored CN-derivative contribution dCN_i/dR towards neighbour k.
Mirrors CP2K's dcnum_type entries: `dval` = dCN/dR along the unit vector to
neighbour `k`, `rik` = R_i - R_k (the displacement used for the direction).
~~~~

**[678]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
@brief Axilrod–Teller–Muto three-body C9 (CP2K qs_dispersion_d3 doabc).
~~~~

**[679]** `src/cpu/gpw/internal/dftd3.cpp`

~~~~text
D3 ATM uses s9 = s6 (CP2K qs_dispersion_d3), independent of BJ s8.
~~~~

### Quantum ESPRESSO, further remarks

**[680]** `include/atomiverse/core/planewave/dispersion.h`

~~~~text
Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010);
Becke–Johnson damping: Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32,
1456 (2011). Periodic lattice sums follow QE's `pbcedisp`,
`pbcthreebody` and `pbcgdisp`. Requires `XCType::PBE` and atomic numbers
covered by the shared D3 tables (`dispersion::D3Params::supports_element`).
~~~~

**[681]** `include/atomiverse/cpu/planewave/internal/periodic_d2.h`

~~~~text
Every pair and periodic image within `model.cutoff_bohr` (QE
`energy_london`, `force_london`, `stres_london`). Each pair i < j is one
translation orbit over all images; a self pair uses the positive half of
its images, which equals QE's ½ Σ_ij over the full sum.
@param frame Atoms [Å], atomic numbers and the periodic cell.
@param model Scale, cutoff and per-element parameters.
@return The term in atomic units, forces for every local atom.
@throws std::invalid_argument for coincident atoms or unsupported
        species; as `DispersionGeometry`.
~~~~

**[682]** `include/atomiverse/cpu/planewave/internal/periodic_d3.h`

~~~~text
Two-body sum over pairs within √9000 Bohr, coordination numbers and the
optional ATM triangles within 40 Bohr, then the C6 chain rule through the
coordination numbers (QE `pbcgdisp`). Each pair and each triangle is one
translation orbit: the least site sits at translation zero, a self pair
uses only the positive half of its images.
@param frame Atoms [Å], atomic numbers and the periodic cell.
@param model Damping and the three-body switch.
@return The term in atomic units, forces for every local atom.
@throws std::invalid_argument for coincident atoms or unsupported
        species; as `DispersionGeometry`.
~~~~

### DFTB+, further remarks

**[683]** `include/atomiverse/cpu/semiempirical/dftb3.h`

~~~~text
Third-order self-consistent-charge DFTB (Gaus et al., J. Chem. Theory
Comput. **7**, 931 (2011), DOI 10.1021/ct100684s) on top of the
Elstner DFTB2 skeleton: electronic tight-binding + second-order SCC +
third-order charge fluctuation (\(U^{\mathrm{d}}\), \(\Gamma_{AB}\)) +
pair repulsive. Integrals, onsite energies and Hubbard \(U\) come from
static 3ob-3-1 or mio-style tables (no runtime
`.skf` parser, no public factory). Third-order Hubbard derivatives
\(U^{\mathrm d}=dU/dq\) are **not** in that table — they are explicit
`hubbard_du_ha` input
[Ha] (atomic units, as in DFTB+ HubbardDerivs / SpinConstants — NOT eV).
Supported Z: 1, 6, 7, 8; any other element or missing pair throws.
~~~~

### xtb, further remarks

**[684]** `include/atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h`

~~~~text
Archived xTB 6.7.1 gradient and Hessian pin conversion [Å/bohr].
~~~~

**[685]** `include/atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh`

~~~~text
Each supported atom has two consecutive shells. Gamma3 is per atom,
already negated from xtb for electron excess q. All matrices are symmetric.
~~~~

**[686]** `src/cpu/semiempirical/gfn0.cpp`

~~~~text
Match the XYZ coordinates in the xTB 6.8.0 gradient file. The fitted
Hamiltonian still uses its own kGfn0EvToAu energy scale.
~~~~

### Amber, further remarks

**[687]** `src/cpu/observe/resp_charges.cpp`

~~~~text
Amber resp.F matbld/rstran/charge_opt, with an exact zero in the
multiplier corner. Keep the unmodified lower triangle across solves.
~~~~

### Sun Microsystems fdlibm, further remarks

**[688]** `include/atomiverse/cpu/potentials/ewald_erfc.h`

~~~~text
fdlibm coefficients (s_erf.c).
~~~~

## Licence texts

GPL-2.0 is in `LICENSE`.

### Apache License 2.0

~~~~text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
~~~~

### NOTICE of PySCF 2.15.1

~~~~text
Copyright 2014-2024 The PySCF Developers.
PySCF (www.pyscf.org) was developed by:

Qiming Sun
Sandeep Sharma (University of Colorado Boulder)
Alexander Sokolov (The Ohio State University)
George H. Booth (King's College London)
Wirawan Purwanto (William & Mary)
Sheng Guo (Caltech)
Sebastian Wouters (Ghent University)
Zhendong Li (Beijing Normal University)
Jun Yang (Hong Kong University)
Carlos Jimenez-Hoyos (Wesleyan University)
Junzi Liu (John Hopkins; University of Science and Technology Beijing)
Garnet Chan (Princeton University; Caltech)
Timothy Berkelbach (Princeton University; University of Chicago; CCQ)
James D. McClain (Princeton University; Caltech)
Nick Blunt (LBNL)
Elvira Sayfutyarova (Princeton University; Yale University)
Jan Hermann (MPI)
Peter Koval (Donostia International Physics Center)
Marc Barbry (CFM Materials Physics Center; Simbeyond)
Susi Lehtola (LBNL; University of Helsinki; MolSSI)
Paul J. Robinson (UCLA)
Narbe Mardirossian (Caltech)
Lucas Wagner (University of Illinois)
Mark J. Williamson (Cambridge University)
Boxiao Zheng (Princeton University)
Bastien Mussard (University of Colorado Boulder)
Kevin Koh (University of Notre dame)
Janus Juul Eriksen (Johannes Gutenberg University Mainz)
Li Chen (University of Illinois)
Junhao Li (Cornell University)
Vijay Gopal Chilkuri (LPCQ)
Zhihao Cui (Caltech)
Nikolay A. Bogdanov (MPI FKF Stuttgart)
Artem Pulkin (Caltech)
James E. T. Smith (CCQ, Flatiron Institute)
Chong Sun (Caltech)
Jason Yu (Caltech)
Shining Sun (Caltech)
Alec White (Caltech)
Bryan Lau (Columbia University)
Matthew R. Hermes (University of Chicago)
Yang Gao (Caltech)
Xiao Wang (CCQ)
Henry Schurkus (Caltech)
Jia Chen (University of Florida)
Henrik Larsson (Caltech)
Shiv Upadhyay (University of Pittsburgh)
Samragni Banerjee (The Ohio State University)
Matthew Treinish (IBM)
Xing Zhang (Caltech)
Tianyu Zhu (Caltech)
Lee-Ping Wang (UC Davis)
Kevin Gasperich (University of Pittsburgh)
Jesse Gorzinski (IBM)
Zhi Wang (University of Chicago)
Maximilian Scheurer (Ruprecht-Karls University)
Peng Bao (Chinese Academy of Sciences)
Peter Pinski (HQS Quantum Simulations)
Oliver Backhouse (King's College London)
Matthew Chan (Tencent America LLC)
Verena A. Neufeld (Columbia University)
Max Nusspickel (King's College London)
Abdelrahman Ahmed (The Ohio State University)
Terrence Stahl (The Ohio State University)
Hung Q. Pham (Columbia University)
Eric Hermes
Hongzhou Ye
Huanchen Zhai
Kevin Focke
Matthias Degroote
Muhammad Firmansyah Kasim
Simon Ewing
Yixiao Chen
Zhenyu Zhu
Shirong Wang
Xubo Wang
Kyle Bystrom
Minye Zhang
Yusuke Kimura
Unathi Koketso Skosana
Matthew R Hennefarth (University of Chicago)
Will Wheeler
Basil Ibrahim
Junjie Yang
Pablo del Mazo Sevillano
Allan Chain
Xin Xing
Seunghoon Lee
Chia-Nan Yeh
Chun-Yu Chow
odidev (from puresoftware)
Nike Dattani
Egor Trushin
Wanja Schulze
Till Hanke
Kevin J. Sung
Jonathan Edward Moussa
Xiaojie Wu
Pavel Pokhilko
Frédéric Chapoton
Daniel King
Jiachen Li
Felipe S. S. Schneider
Aniruddha Seal
Peter Reinholdt
Christopher Hillenbrand
scohenjanes5
Michal Krompiec
Victor Yu
James Serna (The Ohio State University)
Brian Zhao
Juan Jose Aucar
Ivan Chernyshov
kvkarandashev
Jonas Greiner
Steffen Thomas
Ethan Vo
Raehyun Kim
Sebastian Ehlert
Thijs Vogels
Andrew Jenkins
Al Nejati
Oskar Weser
Yuanheng Wang (ByteDance Seed)
Weitang Li
Sander Cohen-Janes
Yu Jin
Dayou Zhang
Kori Smyser
Nathan Gillispie
Ning-Yuan Chen
Chaoqun Zhang
Anton Rikus
Jonathon Vandezande
Jakub Lang
Erwan Privat
Emerson Hsieh
Helen Clifford
Lin Han
Tai Wang
Zhichen Pu
Sahil Mathur
Vandan Revanur
Justin K. Kirkland
Manas Sharma
Christian Gogolin
psiQAQ
Zewei Li
Bhavnesh Jangid
shaneraphel
Jinhao Hu
Lily Dolin
Kousuke Nakano
Jiashu Liang
Shan Yu
Frederic Petrignani
Ishaan Gupta
Mike Towler
Oliver Lee
Arpan Choudhury
Garrett DuCharme
Jincheng Yu
Weitao Yang
Chandra Teja Pannem

---
* This list is not the contribution order. The order is roughly based on the
  time of the first commit from each contributor.
* Affiliations may not be the present affiliation of each contributor. If you
  wish to update your affiliation to any form you like, please write email to
  Xing Zhang (xzhang8@caltech.edu) or Qiming Sun (osirpt.sun@gmail.com)
~~~~

### BSD 2-Clause License of libcint

libcint 5.0.0 and earlier; version 6 is under Apache-2.0.

~~~~text
Copyright (c) 2012, Qiming Sun
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
~~~~

### BSD 3-Clause License of the CP2K grid library

~~~~text
BSD 3-Clause License

Copyright (c) 2000-2026, CP2K developers group
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
~~~~

### BSD 3-Clause License of OpenBLAS

~~~~text
Copyright (c) 2011-2014, The OpenBLAS Project
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   1. Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the
      distribution.
   3. Neither the name of the OpenBLAS project nor the names of
      its contributors may be used to endorse or promote products
      derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
~~~~

### GNU Lesser General Public License 3.0

It adds permissions to the GNU General Public License 3.0, which follows it.

~~~~text
                   GNU LESSER GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.


  This version of the GNU Lesser General Public License incorporates
the terms and conditions of version 3 of the GNU General Public
License, supplemented by the additional permissions listed below.

  0. Additional Definitions.

  As used herein, "this License" refers to version 3 of the GNU Lesser
General Public License, and the "GNU GPL" refers to version 3 of the GNU
General Public License.

  "The Library" refers to a covered work governed by this License,
other than an Application or a Combined Work as defined below.

  An "Application" is any work that makes use of an interface provided
by the Library, but which is not otherwise based on the Library.
Defining a subclass of a class defined by the Library is deemed a mode
of using an interface provided by the Library.

  A "Combined Work" is a work produced by combining or linking an
Application with the Library.  The particular version of the Library
with which the Combined Work was made is also called the "Linked
Version".

  The "Minimal Corresponding Source" for a Combined Work means the
Corresponding Source for the Combined Work, excluding any source code
for portions of the Combined Work that, considered in isolation, are
based on the Application, and not on the Linked Version.

  The "Corresponding Application Code" for a Combined Work means the
object code and/or source code for the Application, including any data
and utility programs needed for reproducing the Combined Work from the
Application, but excluding the System Libraries of the Combined Work.

  1. Exception to Section 3 of the GNU GPL.

  You may convey a covered work under sections 3 and 4 of this License
without being bound by section 3 of the GNU GPL.

  2. Conveying Modified Versions.

  If you modify a copy of the Library, and, in your modifications, a
facility refers to a function or data to be supplied by an Application
that uses the facility (other than as an argument passed when the
facility is invoked), then you may convey a copy of the modified
version:

   a) under this License, provided that you make a good faith effort to
   ensure that, in the event an Application does not supply the
   function or data, the facility still operates, and performs
   whatever part of its purpose remains meaningful, or

   b) under the GNU GPL, with none of the additional permissions of
   this License applicable to that copy.

  3. Object Code Incorporating Material from Library Header Files.

  The object code form of an Application may incorporate material from
a header file that is part of the Library.  You may convey such object
code under terms of your choice, provided that, if the incorporated
material is not limited to numerical parameters, data structure
layouts and accessors, or small macros, inline functions and templates
(ten or fewer lines in length), you do both of the following:

   a) Give prominent notice with each copy of the object code that the
   Library is used in it and that the Library and its use are
   covered by this License.

   b) Accompany the object code with a copy of the GNU GPL and this license
   document.

  4. Combined Works.

  You may convey a Combined Work under terms of your choice that,
taken together, effectively do not restrict modification of the
portions of the Library contained in the Combined Work and reverse
engineering for debugging such modifications, if you also do each of
the following:

   a) Give prominent notice with each copy of the Combined Work that
   the Library is used in it and that the Library and its use are
   covered by this License.

   b) Accompany the Combined Work with a copy of the GNU GPL and this license
   document.

   c) For a Combined Work that displays copyright notices during
   execution, include the copyright notice for the Library among
   these notices, as well as a reference directing the user to the
   copies of the GNU GPL and this license document.

   d) Do one of the following:

       0) Convey the Minimal Corresponding Source under the terms of this
       License, and the Corresponding Application Code in a form
       suitable for, and under terms that permit, the user to
       recombine or relink the Application with a modified version of
       the Linked Version to produce a modified Combined Work, in the
       manner specified by section 6 of the GNU GPL for conveying
       Corresponding Source.

       1) Use a suitable shared library mechanism for linking with the
       Library.  A suitable mechanism is one that (a) uses at run time
       a copy of the Library already present on the user's computer
       system, and (b) will operate properly with a modified version
       of the Library that is interface-compatible with the Linked
       Version.

   e) Provide Installation Information, but only if you would otherwise
   be required to provide such information under section 6 of the
   GNU GPL, and only to the extent that such information is
   necessary to install and execute a modified version of the
   Combined Work produced by recombining or relinking the
   Application with a modified version of the Linked Version. (If
   you use option 4d0, the Installation Information must accompany
   the Minimal Corresponding Source and Corresponding Application
   Code. If you use option 4d1, you must provide the Installation
   Information in the manner specified by section 6 of the GNU GPL
   for conveying Corresponding Source.)

  5. Combined Libraries.

  You may place library facilities that are a work based on the
Library side by side in a single library together with other library
facilities that are not Applications and are not covered by this
License, and convey such a combined library under terms of your
choice, if you do both of the following:

   a) Accompany the combined library with a copy of the same work based
   on the Library, uncombined with any other library facilities,
   conveyed under the terms of this License.

   b) Give prominent notice with the combined library that part of it
   is a work based on the Library, and explaining where to find the
   accompanying uncombined form of the same work.

  6. Revised Versions of the GNU Lesser General Public License.

  The Free Software Foundation may publish revised and/or new versions
of the GNU Lesser General Public License from time to time. Such new
versions will be similar in spirit to the present version, but may
differ in detail to address new problems or concerns.

  Each version is given a distinguishing version number. If the
Library as you received it specifies that a certain numbered version
of the GNU Lesser General Public License "or any later version"
applies to it, you have the option of following the terms and
conditions either of that published version or of any later version
published by the Free Software Foundation. If the Library as you
received it does not specify a version number of the GNU Lesser
General Public License, you may choose any version of the GNU Lesser
General Public License ever published by the Free Software Foundation.

  If the Library as you received it specifies that a proxy can decide
whether future versions of the GNU Lesser General Public License shall
apply, that proxy's public statement of acceptance of any version is
permanent authorization for you to choose that version for the
Library.
~~~~

### GNU General Public License 3.0

~~~~text
                    GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

                            Preamble

  The GNU General Public License is a free, copyleft license for
software and other kinds of works.

  The licenses for most software and other practical works are designed
to take away your freedom to share and change the works.  By contrast,
the GNU General Public License is intended to guarantee your freedom to
share and change all versions of a program--to make sure it remains free
software for all its users.  We, the Free Software Foundation, use the
GNU General Public License for most of our software; it applies also to
any other work released this way by its authors.  You can apply it to
your programs, too.

  When we speak of free software, we are referring to freedom, not
price.  Our General Public Licenses are designed to make sure that you
have the freedom to distribute copies of free software (and charge for
them if you wish), that you receive source code or can get it if you
want it, that you can change the software or use pieces of it in new
free programs, and that you know you can do these things.

  To protect your rights, we need to prevent others from denying you
these rights or asking you to surrender the rights.  Therefore, you have
certain responsibilities if you distribute copies of the software, or if
you modify it: responsibilities to respect the freedom of others.

  For example, if you distribute copies of such a program, whether
gratis or for a fee, you must pass on to the recipients the same
freedoms that you received.  You must make sure that they, too, receive
or can get the source code.  And you must show them these terms so they
know their rights.

  Developers that use the GNU GPL protect your rights with two steps:
(1) assert copyright on the software, and (2) offer you this License
giving you legal permission to copy, distribute and/or modify it.

  For the developers' and authors' protection, the GPL clearly explains
that there is no warranty for this free software.  For both users' and
authors' sake, the GPL requires that modified versions be marked as
changed, so that their problems will not be attributed erroneously to
authors of previous versions.

  Some devices are designed to deny users access to install or run
modified versions of the software inside them, although the manufacturer
can do so.  This is fundamentally incompatible with the aim of
protecting users' freedom to change the software.  The systematic
pattern of such abuse occurs in the area of products for individuals to
use, which is precisely where it is most unacceptable.  Therefore, we
have designed this version of the GPL to prohibit the practice for those
products.  If such problems arise substantially in other domains, we
stand ready to extend this provision to those domains in future versions
of the GPL, as needed to protect the freedom of users.

  Finally, every program is threatened constantly by software patents.
States should not allow patents to restrict development and use of
software on general-purpose computers, but in those that do, we wish to
avoid the special danger that patents applied to a free program could
make it effectively proprietary.  To prevent this, the GPL assures that
patents cannot be used to render the program non-free.

  The precise terms and conditions for copying, distribution and
modification follow.

                       TERMS AND CONDITIONS

  0. Definitions.

  "This License" refers to version 3 of the GNU General Public License.

  "Copyright" also means copyright-like laws that apply to other kinds of
works, such as semiconductor masks.

  "The Program" refers to any copyrightable work licensed under this
License.  Each licensee is addressed as "you".  "Licensees" and
"recipients" may be individuals or organizations.

  To "modify" a work means to copy from or adapt all or part of the work
in a fashion requiring copyright permission, other than the making of an
exact copy.  The resulting work is called a "modified version" of the
earlier work or a work "based on" the earlier work.

  A "covered work" means either the unmodified Program or a work based
on the Program.

  To "propagate" a work means to do anything with it that, without
permission, would make you directly or secondarily liable for
infringement under applicable copyright law, except executing it on a
computer or modifying a private copy.  Propagation includes copying,
distribution (with or without modification), making available to the
public, and in some countries other activities as well.

  To "convey" a work means any kind of propagation that enables other
parties to make or receive copies.  Mere interaction with a user through
a computer network, with no transfer of a copy, is not conveying.

  An interactive user interface displays "Appropriate Legal Notices"
to the extent that it includes a convenient and prominently visible
feature that (1) displays an appropriate copyright notice, and (2)
tells the user that there is no warranty for the work (except to the
extent that warranties are provided), that licensees may convey the
work under this License, and how to view a copy of this License.  If
the interface presents a list of user commands or options, such as a
menu, a prominent item in the list meets this criterion.

  1. Source Code.

  The "source code" for a work means the preferred form of the work
for making modifications to it.  "Object code" means any non-source
form of a work.

  A "Standard Interface" means an interface that either is an official
standard defined by a recognized standards body, or, in the case of
interfaces specified for a particular programming language, one that
is widely used among developers working in that language.

  The "System Libraries" of an executable work include anything, other
than the work as a whole, that (a) is included in the normal form of
packaging a Major Component, but which is not part of that Major
Component, and (b) serves only to enable use of the work with that
Major Component, or to implement a Standard Interface for which an
implementation is available to the public in source code form.  A
"Major Component", in this context, means a major essential component
(kernel, window system, and so on) of the specific operating system
(if any) on which the executable work runs, or a compiler used to
produce the work, or an object code interpreter used to run it.

  The "Corresponding Source" for a work in object code form means all
the source code needed to generate, install, and (for an executable
work) run the object code and to modify the work, including scripts to
control those activities.  However, it does not include the work's
System Libraries, or general-purpose tools or generally available free
programs which are used unmodified in performing those activities but
which are not part of the work.  For example, Corresponding Source
includes interface definition files associated with source files for
the work, and the source code for shared libraries and dynamically
linked subprograms that the work is specifically designed to require,
such as by intimate data communication or control flow between those
subprograms and other parts of the work.

  The Corresponding Source need not include anything that users
can regenerate automatically from other parts of the Corresponding
Source.

  The Corresponding Source for a work in source code form is that
same work.

  2. Basic Permissions.

  All rights granted under this License are granted for the term of
copyright on the Program, and are irrevocable provided the stated
conditions are met.  This License explicitly affirms your unlimited
permission to run the unmodified Program.  The output from running a
covered work is covered by this License only if the output, given its
content, constitutes a covered work.  This License acknowledges your
rights of fair use or other equivalent, as provided by copyright law.

  You may make, run and propagate covered works that you do not
convey, without conditions so long as your license otherwise remains
in force.  You may convey covered works to others for the sole purpose
of having them make modifications exclusively for you, or provide you
with facilities for running those works, provided that you comply with
the terms of this License in conveying all material for which you do
not control copyright.  Those thus making or running the covered works
for you must do so exclusively on your behalf, under your direction
and control, on terms that prohibit them from making any copies of
your copyrighted material outside their relationship with you.

  Conveying under any other circumstances is permitted solely under
the conditions stated below.  Sublicensing is not allowed; section 10
makes it unnecessary.

  3. Protecting Users' Legal Rights From Anti-Circumvention Law.

  No covered work shall be deemed part of an effective technological
measure under any applicable law fulfilling obligations under article
11 of the WIPO copyright treaty adopted on 20 December 1996, or
similar laws prohibiting or restricting circumvention of such
measures.

  When you convey a covered work, you waive any legal power to forbid
circumvention of technological measures to the extent such circumvention
is effected by exercising rights under this License with respect to
the covered work, and you disclaim any intention to limit operation or
modification of the work as a means of enforcing, against the work's
users, your or third parties' legal rights to forbid circumvention of
technological measures.

  4. Conveying Verbatim Copies.

  You may convey verbatim copies of the Program's source code as you
receive it, in any medium, provided that you conspicuously and
appropriately publish on each copy an appropriate copyright notice;
keep intact all notices stating that this License and any
non-permissive terms added in accord with section 7 apply to the code;
keep intact all notices of the absence of any warranty; and give all
recipients a copy of this License along with the Program.

  You may charge any price or no price for each copy that you convey,
and you may offer support or warranty protection for a fee.

  5. Conveying Modified Source Versions.

  You may convey a work based on the Program, or the modifications to
produce it from the Program, in the form of source code under the
terms of section 4, provided that you also meet all of these conditions:

    a) The work must carry prominent notices stating that you modified
    it, and giving a relevant date.

    b) The work must carry prominent notices stating that it is
    released under this License and any conditions added under section
    7.  This requirement modifies the requirement in section 4 to
    "keep intact all notices".

    c) You must license the entire work, as a whole, under this
    License to anyone who comes into possession of a copy.  This
    License will therefore apply, along with any applicable section 7
    additional terms, to the whole of the work, and all its parts,
    regardless of how they are packaged.  This License gives no
    permission to license the work in any other way, but it does not
    invalidate such permission if you have separately received it.

    d) If the work has interactive user interfaces, each must display
    Appropriate Legal Notices; however, if the Program has interactive
    interfaces that do not display Appropriate Legal Notices, your
    work need not make them do so.

  A compilation of a covered work with other separate and independent
works, which are not by their nature extensions of the covered work,
and which are not combined with it such as to form a larger program,
in or on a volume of a storage or distribution medium, is called an
"aggregate" if the compilation and its resulting copyright are not
used to limit the access or legal rights of the compilation's users
beyond what the individual works permit.  Inclusion of a covered work
in an aggregate does not cause this License to apply to the other
parts of the aggregate.

  6. Conveying Non-Source Forms.

  You may convey a covered work in object code form under the terms
of sections 4 and 5, provided that you also convey the
machine-readable Corresponding Source under the terms of this License,
in one of these ways:

    a) Convey the object code in, or embodied in, a physical product
    (including a physical distribution medium), accompanied by the
    Corresponding Source fixed on a durable physical medium
    customarily used for software interchange.

    b) Convey the object code in, or embodied in, a physical product
    (including a physical distribution medium), accompanied by a
    written offer, valid for at least three years and valid for as
    long as you offer spare parts or customer support for that product
    model, to give anyone who possesses the object code either (1) a
    copy of the Corresponding Source for all the software in the
    product that is covered by this License, on a durable physical
    medium customarily used for software interchange, for a price no
    more than your reasonable cost of physically performing this
    conveying of source, or (2) access to copy the
    Corresponding Source from a network server at no charge.

    c) Convey individual copies of the object code with a copy of the
    written offer to provide the Corresponding Source.  This
    alternative is allowed only occasionally and noncommercially, and
    only if you received the object code with such an offer, in accord
    with subsection 6b.

    d) Convey the object code by offering access from a designated
    place (gratis or for a charge), and offer equivalent access to the
    Corresponding Source in the same way through the same place at no
    further charge.  You need not require recipients to copy the
    Corresponding Source along with the object code.  If the place to
    copy the object code is a network server, the Corresponding Source
    may be on a different server (operated by you or a third party)
    that supports equivalent copying facilities, provided you maintain
    clear directions next to the object code saying where to find the
    Corresponding Source.  Regardless of what server hosts the
    Corresponding Source, you remain obligated to ensure that it is
    available for as long as needed to satisfy these requirements.

    e) Convey the object code using peer-to-peer transmission, provided
    you inform other peers where the object code and Corresponding
    Source of the work are being offered to the general public at no
    charge under subsection 6d.

  A separable portion of the object code, whose source code is excluded
from the Corresponding Source as a System Library, need not be
included in conveying the object code work.

  A "User Product" is either (1) a "consumer product", which means any
tangible personal property which is normally used for personal, family,
or household purposes, or (2) anything designed or sold for incorporation
into a dwelling.  In determining whether a product is a consumer product,
doubtful cases shall be resolved in favor of coverage.  For a particular
product received by a particular user, "normally used" refers to a
typical or common use of that class of product, regardless of the status
of the particular user or of the way in which the particular user
actually uses, or expects or is expected to use, the product.  A product
is a consumer product regardless of whether the product has substantial
commercial, industrial or non-consumer uses, unless such uses represent
the only significant mode of use of the product.

  "Installation Information" for a User Product means any methods,
procedures, authorization keys, or other information required to install
and execute modified versions of a covered work in that User Product from
a modified version of its Corresponding Source.  The information must
suffice to ensure that the continued functioning of the modified object
code is in no case prevented or interfered with solely because
modification has been made.

  If you convey an object code work under this section in, or with, or
specifically for use in, a User Product, and the conveying occurs as
part of a transaction in which the right of possession and use of the
User Product is transferred to the recipient in perpetuity or for a
fixed term (regardless of how the transaction is characterized), the
Corresponding Source conveyed under this section must be accompanied
by the Installation Information.  But this requirement does not apply
if neither you nor any third party retains the ability to install
modified object code on the User Product (for example, the work has
been installed in ROM).

  The requirement to provide Installation Information does not include a
requirement to continue to provide support service, warranty, or updates
for a work that has been modified or installed by the recipient, or for
the User Product in which it has been modified or installed.  Access to a
network may be denied when the modification itself materially and
adversely affects the operation of the network or violates the rules and
protocols for communication across the network.

  Corresponding Source conveyed, and Installation Information provided,
in accord with this section must be in a format that is publicly
documented (and with an implementation available to the public in
source code form), and must require no special password or key for
unpacking, reading or copying.

  7. Additional Terms.

  "Additional permissions" are terms that supplement the terms of this
License by making exceptions from one or more of its conditions.
Additional permissions that are applicable to the entire Program shall
be treated as though they were included in this License, to the extent
that they are valid under applicable law.  If additional permissions
apply only to part of the Program, that part may be used separately
under those permissions, but the entire Program remains governed by
this License without regard to the additional permissions.

  When you convey a copy of a covered work, you may at your option
remove any additional permissions from that copy, or from any part of
it.  (Additional permissions may be written to require their own
removal in certain cases when you modify the work.)  You may place
additional permissions on material, added by you to a covered work,
for which you have or can give appropriate copyright permission.

  Notwithstanding any other provision of this License, for material you
add to a covered work, you may (if authorized by the copyright holders of
that material) supplement the terms of this License with terms:

    a) Disclaiming warranty or limiting liability differently from the
    terms of sections 15 and 16 of this License; or

    b) Requiring preservation of specified reasonable legal notices or
    author attributions in that material or in the Appropriate Legal
    Notices displayed by works containing it; or

    c) Prohibiting misrepresentation of the origin of that material, or
    requiring that modified versions of such material be marked in
    reasonable ways as different from the original version; or

    d) Limiting the use for publicity purposes of names of licensors or
    authors of the material; or

    e) Declining to grant rights under trademark law for use of some
    trade names, trademarks, or service marks; or

    f) Requiring indemnification of licensors and authors of that
    material by anyone who conveys the material (or modified versions of
    it) with contractual assumptions of liability to the recipient, for
    any liability that these contractual assumptions directly impose on
    those licensors and authors.

  All other non-permissive additional terms are considered "further
restrictions" within the meaning of section 10.  If the Program as you
received it, or any part of it, contains a notice stating that it is
governed by this License along with a term that is a further
restriction, you may remove that term.  If a license document contains
a further restriction but permits relicensing or conveying under this
License, you may add to a covered work material governed by the terms
of that license document, provided that the further restriction does
not survive such relicensing or conveying.

  If you add terms to a covered work in accord with this section, you
must place, in the relevant source files, a statement of the
additional terms that apply to those files, or a notice indicating
where to find the applicable terms.

  Additional terms, permissive or non-permissive, may be stated in the
form of a separately written license, or stated as exceptions;
the above requirements apply either way.

  8. Termination.

  You may not propagate or modify a covered work except as expressly
provided under this License.  Any attempt otherwise to propagate or
modify it is void, and will automatically terminate your rights under
this License (including any patent licenses granted under the third
paragraph of section 11).

  However, if you cease all violation of this License, then your
license from a particular copyright holder is reinstated (a)
provisionally, unless and until the copyright holder explicitly and
finally terminates your license, and (b) permanently, if the copyright
holder fails to notify you of the violation by some reasonable means
prior to 60 days after the cessation.

  Moreover, your license from a particular copyright holder is
reinstated permanently if the copyright holder notifies you of the
violation by some reasonable means, this is the first time you have
received notice of violation of this License (for any work) from that
copyright holder, and you cure the violation prior to 30 days after
your receipt of the notice.

  Termination of your rights under this section does not terminate the
licenses of parties who have received copies or rights from you under
this License.  If your rights have been terminated and not permanently
reinstated, you do not qualify to receive new licenses for the same
material under section 10.

  9. Acceptance Not Required for Having Copies.

  You are not required to accept this License in order to receive or
run a copy of the Program.  Ancillary propagation of a covered work
occurring solely as a consequence of using peer-to-peer transmission
to receive a copy likewise does not require acceptance.  However,
nothing other than this License grants you permission to propagate or
modify any covered work.  These actions infringe copyright if you do
not accept this License.  Therefore, by modifying or propagating a
covered work, you indicate your acceptance of this License to do so.

  10. Automatic Licensing of Downstream Recipients.

  Each time you convey a covered work, the recipient automatically
receives a license from the original licensors, to run, modify and
propagate that work, subject to this License.  You are not responsible
for enforcing compliance by third parties with this License.

  An "entity transaction" is a transaction transferring control of an
organization, or substantially all assets of one, or subdividing an
organization, or merging organizations.  If propagation of a covered
work results from an entity transaction, each party to that
transaction who receives a copy of the work also receives whatever
licenses to the work the party's predecessor in interest had or could
give under the previous paragraph, plus a right to possession of the
Corresponding Source of the work from the predecessor in interest, if
the predecessor has it or can get it with reasonable efforts.

  You may not impose any further restrictions on the exercise of the
rights granted or affirmed under this License.  For example, you may
not impose a license fee, royalty, or other charge for exercise of
rights granted under this License, and you may not initiate litigation
(including a cross-claim or counterclaim in a lawsuit) alleging that
any patent claim is infringed by making, using, selling, offering for
sale, or importing the Program or any portion of it.

  11. Patents.

  A "contributor" is a copyright holder who authorizes use under this
License of the Program or a work on which the Program is based.  The
work thus licensed is called the contributor's "contributor version".

  A contributor's "essential patent claims" are all patent claims
owned or controlled by the contributor, whether already acquired or
hereafter acquired, that would be infringed by some manner, permitted
by this License, of making, using, or selling its contributor version,
but do not include claims that would be infringed only as a
consequence of further modification of the contributor version.  For
purposes of this definition, "control" includes the right to grant
patent sublicenses in a manner consistent with the requirements of
this License.

  Each contributor grants you a non-exclusive, worldwide, royalty-free
patent license under the contributor's essential patent claims, to
make, use, sell, offer for sale, import and otherwise run, modify and
propagate the contents of its contributor version.

  In the following three paragraphs, a "patent license" is any express
agreement or commitment, however denominated, not to enforce a patent
(such as an express permission to practice a patent or covenant not to
sue for patent infringement).  To "grant" such a patent license to a
party means to make such an agreement or commitment not to enforce a
patent against the party.

  If you convey a covered work, knowingly relying on a patent license,
and the Corresponding Source of the work is not available for anyone
to copy, free of charge and under the terms of this License, through a
publicly available network server or other readily accessible means,
then you must either (1) cause the Corresponding Source to be so
available, or (2) arrange to deprive yourself of the benefit of the
patent license for this particular work, or (3) arrange, in a manner
consistent with the requirements of this License, to extend the patent
license to downstream recipients.  "Knowingly relying" means you have
actual knowledge that, but for the patent license, your conveying the
covered work in a country, or your recipient's use of the covered work
in a country, would infringe one or more identifiable patents in that
country that you have reason to believe are valid.

  If, pursuant to or in connection with a single transaction or
arrangement, you convey, or propagate by procuring conveyance of, a
covered work, and grant a patent license to some of the parties
receiving the covered work authorizing them to use, propagate, modify
or convey a specific copy of the covered work, then the patent license
you grant is automatically extended to all recipients of the covered
work and works based on it.

  A patent license is "discriminatory" if it does not include within
the scope of its coverage, prohibits the exercise of, or is
conditioned on the non-exercise of one or more of the rights that are
specifically granted under this License.  You may not convey a covered
work if you are a party to an arrangement with a third party that is
in the business of distributing software, under which you make payment
to the third party based on the extent of your activity of conveying
the work, and under which the third party grants, to any of the
parties who would receive the covered work from you, a discriminatory
patent license (a) in connection with copies of the covered work
conveyed by you (or copies made from those copies), or (b) primarily
for and in connection with specific products or compilations that
contain the covered work, unless you entered into that arrangement,
or that patent license was granted, prior to 28 March 2007.

  Nothing in this License shall be construed as excluding or limiting
any implied license or other defenses to infringement that may
otherwise be available to you under applicable patent law.

  12. No Surrender of Others' Freedom.

  If conditions are imposed on you (whether by court order, agreement or
otherwise) that contradict the conditions of this License, they do not
excuse you from the conditions of this License.  If you cannot convey a
covered work so as to satisfy simultaneously your obligations under this
License and any other pertinent obligations, then as a consequence you may
not convey it at all.  For example, if you agree to terms that obligate you
to collect a royalty for further conveying from those to whom you convey
the Program, the only way you could satisfy both those terms and this
License would be to refrain entirely from conveying the Program.

  13. Use with the GNU Affero General Public License.

  Notwithstanding any other provision of this License, you have
permission to link or combine any covered work with a work licensed
under version 3 of the GNU Affero General Public License into a single
combined work, and to convey the resulting work.  The terms of this
License will continue to apply to the part which is the covered work,
but the special requirements of the GNU Affero General Public License,
section 13, concerning interaction through a network will apply to the
combination as such.

  14. Revised Versions of this License.

  The Free Software Foundation may publish revised and/or new versions of
the GNU General Public License from time to time.  Such new versions will
be similar in spirit to the present version, but may differ in detail to
address new problems or concerns.

  Each version is given a distinguishing version number.  If the
Program specifies that a certain numbered version of the GNU General
Public License "or any later version" applies to it, you have the
option of following the terms and conditions either of that numbered
version or of any later version published by the Free Software
Foundation.  If the Program does not specify a version number of the
GNU General Public License, you may choose any version ever published
by the Free Software Foundation.

  If the Program specifies that a proxy can decide which future
versions of the GNU General Public License can be used, that proxy's
public statement of acceptance of a version permanently authorizes you
to choose that version for the Program.

  Later license versions may give you additional or different
permissions.  However, no additional obligations are imposed on any
author or copyright holder as a result of your choosing to follow a
later version.

  15. Disclaimer of Warranty.

  THERE IS NO WARRANTY FOR THE PROGRAM, TO THE EXTENT PERMITTED BY
APPLICABLE LAW.  EXCEPT WHEN OTHERWISE STATED IN WRITING THE COPYRIGHT
HOLDERS AND/OR OTHER PARTIES PROVIDE THE PROGRAM "AS IS" WITHOUT WARRANTY
OF ANY KIND, EITHER EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE.  THE ENTIRE RISK AS TO THE QUALITY AND PERFORMANCE OF THE PROGRAM
IS WITH YOU.  SHOULD THE PROGRAM PROVE DEFECTIVE, YOU ASSUME THE COST OF
ALL NECESSARY SERVICING, REPAIR OR CORRECTION.

  16. Limitation of Liability.

  IN NO EVENT UNLESS REQUIRED BY APPLICABLE LAW OR AGREED TO IN WRITING
WILL ANY COPYRIGHT HOLDER, OR ANY OTHER PARTY WHO MODIFIES AND/OR CONVEYS
THE PROGRAM AS PERMITTED ABOVE, BE LIABLE TO YOU FOR DAMAGES, INCLUDING ANY
GENERAL, SPECIAL, INCIDENTAL OR CONSEQUENTIAL DAMAGES ARISING OUT OF THE
USE OR INABILITY TO USE THE PROGRAM (INCLUDING BUT NOT LIMITED TO LOSS OF
DATA OR DATA BEING RENDERED INACCURATE OR LOSSES SUSTAINED BY YOU OR THIRD
PARTIES OR A FAILURE OF THE PROGRAM TO OPERATE WITH ANY OTHER PROGRAMS),
EVEN IF SUCH HOLDER OR OTHER PARTY HAS BEEN ADVISED OF THE POSSIBILITY OF
SUCH DAMAGES.

  17. Interpretation of Sections 15 and 16.

  If the disclaimer of warranty and limitation of liability provided
above cannot be given local legal effect according to their terms,
reviewing courts shall apply local law that most closely approximates
an absolute waiver of all civil liability in connection with the
Program, unless a warranty or assumption of liability accompanies a
copy of the Program in return for a fee.

                     END OF TERMS AND CONDITIONS

            How to Apply These Terms to Your New Programs

  If you develop a new program, and you want it to be of the greatest
possible use to the public, the best way to achieve this is to make it
free software which everyone can redistribute and change under these terms.

  To do so, attach the following notices to the program.  It is safest
to attach them to the start of each source file to most effectively
state the exclusion of warranty; and each file should have at least
the "copyright" line and a pointer to where the full notice is found.

    <one line to give the program's name and a brief idea of what it does.>
    Copyright (C) <year>  <name of author>

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

Also add information on how to contact you by electronic and paper mail.

  If the program does terminal interaction, make it output a short
notice like this when it starts in an interactive mode:

    <program>  Copyright (C) <year>  <name of author>
    This program comes with ABSOLUTELY NO WARRANTY; for details type `show w'.
    This is free software, and you are welcome to redistribute it
    under certain conditions; type `show c' for details.

The hypothetical commands `show w' and `show c' should show the appropriate
parts of the General Public License.  Of course, your program's commands
might be different; for a GUI interface, you would use an "about box".

  You should also get your employer (if you work as a programmer) or school,
if any, to sign a "copyright disclaimer" for the program, if necessary.
For more information on this, and how to apply and follow the GNU GPL, see
<https://www.gnu.org/licenses/>.

  The GNU General Public License does not permit incorporating your program
into proprietary programs.  If your program is a subroutine library, you
may consider it more useful to permit linking proprietary applications with
the library.  If this is what you want to do, use the GNU Lesser General
Public License instead of this License.  But first, please read
<https://www.gnu.org/licenses/why-not-lgpl.html>.
~~~~

### GNU Lesser General Public License 2.1

~~~~text
                  GNU LESSER GENERAL PUBLIC LICENSE
                       Version 2.1, February 1999

 Copyright (C) 1991, 1999 Free Software Foundation, Inc.
 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

[This is the first released version of the Lesser GPL.  It also counts
 as the successor of the GNU Library Public License, version 2, hence
 the version number 2.1.]

                            Preamble

  The licenses for most software are designed to take away your
freedom to share and change it.  By contrast, the GNU General Public
Licenses are intended to guarantee your freedom to share and change
free software--to make sure the software is free for all its users.

  This license, the Lesser General Public License, applies to some
specially designated software packages--typically libraries--of the
Free Software Foundation and other authors who decide to use it.  You
can use it too, but we suggest you first think carefully about whether
this license or the ordinary General Public License is the better
strategy to use in any particular case, based on the explanations below.

  When we speak of free software, we are referring to freedom of use,
not price.  Our General Public Licenses are designed to make sure that
you have the freedom to distribute copies of free software (and charge
for this service if you wish); that you receive source code or can get
it if you want it; that you can change the software and use pieces of
it in new free programs; and that you are informed that you can do
these things.

  To protect your rights, we need to make restrictions that forbid
distributors to deny you these rights or to ask you to surrender these
rights.  These restrictions translate to certain responsibilities for
you if you distribute copies of the library or if you modify it.

  For example, if you distribute copies of the library, whether gratis
or for a fee, you must give the recipients all the rights that we gave
you.  You must make sure that they, too, receive or can get the source
code.  If you link other code with the library, you must provide
complete object files to the recipients, so that they can relink them
with the library after making changes to the library and recompiling
it.  And you must show them these terms so they know their rights.

  We protect your rights with a two-step method: (1) we copyright the
library, and (2) we offer you this license, which gives you legal
permission to copy, distribute and/or modify the library.

  To protect each distributor, we want to make it very clear that
there is no warranty for the free library.  Also, if the library is
modified by someone else and passed on, the recipients should know
that what they have is not the original version, so that the original
author's reputation will not be affected by problems that might be
introduced by others.

  Finally, software patents pose a constant threat to the existence of
any free program.  We wish to make sure that a company cannot
effectively restrict the users of a free program by obtaining a
restrictive license from a patent holder.  Therefore, we insist that
any patent license obtained for a version of the library must be
consistent with the full freedom of use specified in this license.

  Most GNU software, including some libraries, is covered by the
ordinary GNU General Public License.  This license, the GNU Lesser
General Public License, applies to certain designated libraries, and
is quite different from the ordinary General Public License.  We use
this license for certain libraries in order to permit linking those
libraries into non-free programs.

  When a program is linked with a library, whether statically or using
a shared library, the combination of the two is legally speaking a
combined work, a derivative of the original library.  The ordinary
General Public License therefore permits such linking only if the
entire combination fits its criteria of freedom.  The Lesser General
Public License permits more lax criteria for linking other code with
the library.

  We call this license the "Lesser" General Public License because it
does Less to protect the user's freedom than the ordinary General
Public License.  It also provides other free software developers Less
of an advantage over competing non-free programs.  These disadvantages
are the reason we use the ordinary General Public License for many
libraries.  However, the Lesser license provides advantages in certain
special circumstances.

  For example, on rare occasions, there may be a special need to
encourage the widest possible use of a certain library, so that it becomes
a de-facto standard.  To achieve this, non-free programs must be
allowed to use the library.  A more frequent case is that a free
library does the same job as widely used non-free libraries.  In this
case, there is little to gain by limiting the free library to free
software only, so we use the Lesser General Public License.

  In other cases, permission to use a particular library in non-free
programs enables a greater number of people to use a large body of
free software.  For example, permission to use the GNU C Library in
non-free programs enables many more people to use the whole GNU
operating system, as well as its variant, the GNU/Linux operating
system.

  Although the Lesser General Public License is Less protective of the
users' freedom, it does ensure that the user of a program that is
linked with the Library has the freedom and the wherewithal to run
that program using a modified version of the Library.

  The precise terms and conditions for copying, distribution and
modification follow.  Pay close attention to the difference between a
"work based on the library" and a "work that uses the library".  The
former contains code derived from the library, whereas the latter must
be combined with the library in order to run.

                  GNU LESSER GENERAL PUBLIC LICENSE
   TERMS AND CONDITIONS FOR COPYING, DISTRIBUTION AND MODIFICATION

  0. This License Agreement applies to any software library or other
program which contains a notice placed by the copyright holder or
other authorized party saying it may be distributed under the terms of
this Lesser General Public License (also called "this License").
Each licensee is addressed as "you".

  A "library" means a collection of software functions and/or data
prepared so as to be conveniently linked with application programs
(which use some of those functions and data) to form executables.

  The "Library", below, refers to any such software library or work
which has been distributed under these terms.  A "work based on the
Library" means either the Library or any derivative work under
copyright law: that is to say, a work containing the Library or a
portion of it, either verbatim or with modifications and/or translated
straightforwardly into another language.  (Hereinafter, translation is
included without limitation in the term "modification".)

  "Source code" for a work means the preferred form of the work for
making modifications to it.  For a library, complete source code means
all the source code for all modules it contains, plus any associated
interface definition files, plus the scripts used to control compilation
and installation of the library.

  Activities other than copying, distribution and modification are not
covered by this License; they are outside its scope.  The act of
running a program using the Library is not restricted, and output from
such a program is covered only if its contents constitute a work based
on the Library (independent of the use of the Library in a tool for
writing it).  Whether that is true depends on what the Library does
and what the program that uses the Library does.

  1. You may copy and distribute verbatim copies of the Library's
complete source code as you receive it, in any medium, provided that
you conspicuously and appropriately publish on each copy an
appropriate copyright notice and disclaimer of warranty; keep intact
all the notices that refer to this License and to the absence of any
warranty; and distribute a copy of this License along with the
Library.

  You may charge a fee for the physical act of transferring a copy,
and you may at your option offer warranty protection in exchange for a
fee.

  2. You may modify your copy or copies of the Library or any portion
of it, thus forming a work based on the Library, and copy and
distribute such modifications or work under the terms of Section 1
above, provided that you also meet all of these conditions:

    a) The modified work must itself be a software library.

    b) You must cause the files modified to carry prominent notices
    stating that you changed the files and the date of any change.

    c) You must cause the whole of the work to be licensed at no
    charge to all third parties under the terms of this License.

    d) If a facility in the modified Library refers to a function or a
    table of data to be supplied by an application program that uses
    the facility, other than as an argument passed when the facility
    is invoked, then you must make a good faith effort to ensure that,
    in the event an application does not supply such function or
    table, the facility still operates, and performs whatever part of
    its purpose remains meaningful.

    (For example, a function in a library to compute square roots has
    a purpose that is entirely well-defined independent of the
    application.  Therefore, Subsection 2d requires that any
    application-supplied function or table used by this function must
    be optional: if the application does not supply it, the square
    root function must still compute square roots.)

These requirements apply to the modified work as a whole.  If
identifiable sections of that work are not derived from the Library,
and can be reasonably considered independent and separate works in
themselves, then this License, and its terms, do not apply to those
sections when you distribute them as separate works.  But when you
distribute the same sections as part of a whole which is a work based
on the Library, the distribution of the whole must be on the terms of
this License, whose permissions for other licensees extend to the
entire whole, and thus to each and every part regardless of who wrote
it.

Thus, it is not the intent of this section to claim rights or contest
your rights to work written entirely by you; rather, the intent is to
exercise the right to control the distribution of derivative or
collective works based on the Library.

In addition, mere aggregation of another work not based on the Library
with the Library (or with a work based on the Library) on a volume of
a storage or distribution medium does not bring the other work under
the scope of this License.

  3. You may opt to apply the terms of the ordinary GNU General Public
License instead of this License to a given copy of the Library.  To do
this, you must alter all the notices that refer to this License, so
that they refer to the ordinary GNU General Public License, version 2,
instead of to this License.  (If a newer version than version 2 of the
ordinary GNU General Public License has appeared, then you can specify
that version instead if you wish.)  Do not make any other change in
these notices.

  Once this change is made in a given copy, it is irreversible for
that copy, so the ordinary GNU General Public License applies to all
subsequent copies and derivative works made from that copy.

  This option is useful when you wish to copy part of the code of
the Library into a program that is not a library.

  4. You may copy and distribute the Library (or a portion or
derivative of it, under Section 2) in object code or executable form
under the terms of Sections 1 and 2 above provided that you accompany
it with the complete corresponding machine-readable source code, which
must be distributed under the terms of Sections 1 and 2 above on a
medium customarily used for software interchange.

  If distribution of object code is made by offering access to copy
from a designated place, then offering equivalent access to copy the
source code from the same place satisfies the requirement to
distribute the source code, even though third parties are not
compelled to copy the source along with the object code.

  5. A program that contains no derivative of any portion of the
Library, but is designed to work with the Library by being compiled or
linked with it, is called a "work that uses the Library".  Such a
work, in isolation, is not a derivative work of the Library, and
therefore falls outside the scope of this License.

  However, linking a "work that uses the Library" with the Library
creates an executable that is a derivative of the Library (because it
contains portions of the Library), rather than a "work that uses the
library".  The executable is therefore covered by this License.
Section 6 states terms for distribution of such executables.

  When a "work that uses the Library" uses material from a header file
that is part of the Library, the object code for the work may be a
derivative work of the Library even though the source code is not.
Whether this is true is especially significant if the work can be
linked without the Library, or if the work is itself a library.  The
threshold for this to be true is not precisely defined by law.

  If such an object file uses only numerical parameters, data
structure layouts and accessors, and small macros and small inline
functions (ten lines or less in length), then the use of the object
file is unrestricted, regardless of whether it is legally a derivative
work.  (Executables containing this object code plus portions of the
Library will still fall under Section 6.)

  Otherwise, if the work is a derivative of the Library, you may
distribute the object code for the work under the terms of Section 6.
Any executables containing that work also fall under Section 6,
whether or not they are linked directly with the Library itself.

  6. As an exception to the Sections above, you may also combine or
link a "work that uses the Library" with the Library to produce a
work containing portions of the Library, and distribute that work
under terms of your choice, provided that the terms permit
modification of the work for the customer's own use and reverse
engineering for debugging such modifications.

  You must give prominent notice with each copy of the work that the
Library is used in it and that the Library and its use are covered by
this License.  You must supply a copy of this License.  If the work
during execution displays copyright notices, you must include the
copyright notice for the Library among them, as well as a reference
directing the user to the copy of this License.  Also, you must do one
of these things:

    a) Accompany the work with the complete corresponding
    machine-readable source code for the Library including whatever
    changes were used in the work (which must be distributed under
    Sections 1 and 2 above); and, if the work is an executable linked
    with the Library, with the complete machine-readable "work that
    uses the Library", as object code and/or source code, so that the
    user can modify the Library and then relink to produce a modified
    executable containing the modified Library.  (It is understood
    that the user who changes the contents of definitions files in the
    Library will not necessarily be able to recompile the application
    to use the modified definitions.)

    b) Use a suitable shared library mechanism for linking with the
    Library.  A suitable mechanism is one that (1) uses at run time a
    copy of the library already present on the user's computer system,
    rather than copying library functions into the executable, and (2)
    will operate properly with a modified version of the library, if
    the user installs one, as long as the modified version is
    interface-compatible with the version that the work was made with.

    c) Accompany the work with a written offer, valid for at
    least three years, to give the same user the materials
    specified in Subsection 6a, above, for a charge no more
    than the cost of performing this distribution.

    d) If distribution of the work is made by offering access to copy
    from a designated place, offer equivalent access to copy the above
    specified materials from the same place.

    e) Verify that the user has already received a copy of these
    materials or that you have already sent this user a copy.

  For an executable, the required form of the "work that uses the
Library" must include any data and utility programs needed for
reproducing the executable from it.  However, as a special exception,
the materials to be distributed need not include anything that is
normally distributed (in either source or binary form) with the major
components (compiler, kernel, and so on) of the operating system on
which the executable runs, unless that component itself accompanies
the executable.

  It may happen that this requirement contradicts the license
restrictions of other proprietary libraries that do not normally
accompany the operating system.  Such a contradiction means you cannot
use both them and the Library together in an executable that you
distribute.

  7. You may place library facilities that are a work based on the
Library side-by-side in a single library together with other library
facilities not covered by this License, and distribute such a combined
library, provided that the separate distribution of the work based on
the Library and of the other library facilities is otherwise
permitted, and provided that you do these two things:

    a) Accompany the combined library with a copy of the same work
    based on the Library, uncombined with any other library
    facilities.  This must be distributed under the terms of the
    Sections above.

    b) Give prominent notice with the combined library of the fact
    that part of it is a work based on the Library, and explaining
    where to find the accompanying uncombined form of the same work.

  8. You may not copy, modify, sublicense, link with, or distribute
the Library except as expressly provided under this License.  Any
attempt otherwise to copy, modify, sublicense, link with, or
distribute the Library is void, and will automatically terminate your
rights under this License.  However, parties who have received copies,
or rights, from you under this License will not have their licenses
terminated so long as such parties remain in full compliance.

  9. You are not required to accept this License, since you have not
signed it.  However, nothing else grants you permission to modify or
distribute the Library or its derivative works.  These actions are
prohibited by law if you do not accept this License.  Therefore, by
modifying or distributing the Library (or any work based on the
Library), you indicate your acceptance of this License to do so, and
all its terms and conditions for copying, distributing or modifying
the Library or works based on it.

  10. Each time you redistribute the Library (or any work based on the
Library), the recipient automatically receives a license from the
original licensor to copy, distribute, link with or modify the Library
subject to these terms and conditions.  You may not impose any further
restrictions on the recipients' exercise of the rights granted herein.
You are not responsible for enforcing compliance by third parties with
this License.

  11. If, as a consequence of a court judgment or allegation of patent
infringement or for any other reason (not limited to patent issues),
conditions are imposed on you (whether by court order, agreement or
otherwise) that contradict the conditions of this License, they do not
excuse you from the conditions of this License.  If you cannot
distribute so as to satisfy simultaneously your obligations under this
License and any other pertinent obligations, then as a consequence you
may not distribute the Library at all.  For example, if a patent
license would not permit royalty-free redistribution of the Library by
all those who receive copies directly or indirectly through you, then
the only way you could satisfy both it and this License would be to
refrain entirely from distribution of the Library.

If any portion of this section is held invalid or unenforceable under any
particular circumstance, the balance of the section is intended to apply,
and the section as a whole is intended to apply in other circumstances.

It is not the purpose of this section to induce you to infringe any
patents or other property right claims or to contest validity of any
such claims; this section has the sole purpose of protecting the
integrity of the free software distribution system which is
implemented by public license practices.  Many people have made
generous contributions to the wide range of software distributed
through that system in reliance on consistent application of that
system; it is up to the author/donor to decide if he or she is willing
to distribute software through any other system and a licensee cannot
impose that choice.

This section is intended to make thoroughly clear what is believed to
be a consequence of the rest of this License.

  12. If the distribution and/or use of the Library is restricted in
certain countries either by patents or by copyrighted interfaces, the
original copyright holder who places the Library under this License may add
an explicit geographical distribution limitation excluding those countries,
so that distribution is permitted only in or among countries not thus
excluded.  In such case, this License incorporates the limitation as if
written in the body of this License.

  13. The Free Software Foundation may publish revised and/or new
versions of the Lesser General Public License from time to time.
Such new versions will be similar in spirit to the present version,
but may differ in detail to address new problems or concerns.

Each version is given a distinguishing version number.  If the Library
specifies a version number of this License which applies to it and
"any later version", you have the option of following the terms and
conditions either of that version or of any later version published by
the Free Software Foundation.  If the Library does not specify a
license version number, you may choose any version ever published by
the Free Software Foundation.

  14. If you wish to incorporate parts of the Library into other free
programs whose distribution conditions are incompatible with these,
write to the author to ask for permission.  For software which is
copyrighted by the Free Software Foundation, write to the Free
Software Foundation; we sometimes make exceptions for this.  Our
decision will be guided by the two goals of preserving the free status
of all derivatives of our free software and of promoting the sharing
and reuse of software generally.

                            NO WARRANTY

  15. BECAUSE THE LIBRARY IS LICENSED FREE OF CHARGE, THERE IS NO
WARRANTY FOR THE LIBRARY, TO THE EXTENT PERMITTED BY APPLICABLE LAW.
EXCEPT WHEN OTHERWISE STATED IN WRITING THE COPYRIGHT HOLDERS AND/OR
OTHER PARTIES PROVIDE THE LIBRARY "AS IS" WITHOUT WARRANTY OF ANY
KIND, EITHER EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE.  THE ENTIRE RISK AS TO THE QUALITY AND PERFORMANCE OF THE
LIBRARY IS WITH YOU.  SHOULD THE LIBRARY PROVE DEFECTIVE, YOU ASSUME
THE COST OF ALL NECESSARY SERVICING, REPAIR OR CORRECTION.

  16. IN NO EVENT UNLESS REQUIRED BY APPLICABLE LAW OR AGREED TO IN
WRITING WILL ANY COPYRIGHT HOLDER, OR ANY OTHER PARTY WHO MAY MODIFY
AND/OR REDISTRIBUTE THE LIBRARY AS PERMITTED ABOVE, BE LIABLE TO YOU
FOR DAMAGES, INCLUDING ANY GENERAL, SPECIAL, INCIDENTAL OR
CONSEQUENTIAL DAMAGES ARISING OUT OF THE USE OR INABILITY TO USE THE
LIBRARY (INCLUDING BUT NOT LIMITED TO LOSS OF DATA OR DATA BEING
RENDERED INACCURATE OR LOSSES SUSTAINED BY YOU OR THIRD PARTIES OR A
FAILURE OF THE LIBRARY TO OPERATE WITH ANY OTHER SOFTWARE), EVEN IF
SUCH HOLDER OR OTHER PARTY HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH
DAMAGES.

                     END OF TERMS AND CONDITIONS

           How to Apply These Terms to Your New Libraries

  If you develop a new library, and you want it to be of the greatest
possible use to the public, we recommend making it free software that
everyone can redistribute and change.  You can do so by permitting
redistribution under these terms (or, alternatively, under the terms of the
ordinary General Public License).

  To apply these terms, attach the following notices to the library.  It is
safest to attach them to the start of each source file to most effectively
convey the exclusion of warranty; and each file should have at least the
"copyright" line and a pointer to where the full notice is found.

    <one line to give the library's name and a brief idea of what it does.>
    Copyright (C) <year>  <name of author>

    This library is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public
    License as published by the Free Software Foundation; either
    version 2.1 of the License, or (at your option) any later version.

    This library is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public
    License along with this library; if not, write to the Free Software
    Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

Also add information on how to contact you by electronic and paper mail.

You should also get your employer (if you work as a programmer) or your
school, if any, to sign a "copyright disclaimer" for the library, if
necessary.  Here is a sample; alter the names:

  Yoyodyne, Inc., hereby disclaims all copyright interest in the
  library `Frob' (a library for tweaking knobs) written by James Random Hacker.

  <signature of Ty Coon>, 1 April 1990
  Ty Coon, President of Vice

That's all there is to it!
~~~~

### Mozilla Public License 2.0

Until the notices were moved, `src/cpu/xc/wb97m/MPL-2.0.txt` held this text. It is the file that the notices of the `wb97m` sources refer to.

~~~~text
Mozilla Public License Version 2.0
==================================

1. Definitions
--------------

1.1. "Contributor"
    means each individual or legal entity that creates, contributes to
    the creation of, or owns Covered Software.

1.2. "Contributor Version"
    means the combination of the Contributions of others (if any) used
    by a Contributor and that particular Contributor's Contribution.

1.3. "Contribution"
    means Covered Software of a particular Contributor.

1.4. "Covered Software"
    means Source Code Form to which the initial Contributor has attached
    the notice in Exhibit A, the Executable Form of such Source Code
    Form, and Modifications of such Source Code Form, in each case
    including portions thereof.

1.5. "Incompatible With Secondary Licenses"
    means

    (a) that the initial Contributor has attached the notice described
        in Exhibit B to the Covered Software; or

    (b) that the Covered Software was made available under the terms of
        version 1.1 or earlier of the License, but not also under the
        terms of a Secondary License.

1.6. "Executable Form"
    means any form of the work other than Source Code Form.

1.7. "Larger Work"
    means a work that combines Covered Software with other material, in
    a separate file or files, that is not Covered Software.

1.8. "License"
    means this document.

1.9. "Licensable"
    means having the right to grant, to the maximum extent possible,
    whether at the time of the initial grant or subsequently, any and
    all of the rights conveyed by this License.

1.10. "Modifications"
    means any of the following:

    (a) any file in Source Code Form that results from an addition to,
        deletion from, or modification of the contents of Covered
        Software; or

    (b) any new file in Source Code Form that contains any Covered
        Software.

1.11. "Patent Claims" of a Contributor
    means any patent claim(s), including without limitation, method,
    process, and apparatus claims, in any patent Licensable by such
    Contributor that would be infringed, but for the grant of the
    License, by the making, using, selling, offering for sale, having
    made, import, or transfer of either its Contributions or its
    Contributor Version.

1.12. "Secondary License"
    means either the GNU General Public License, Version 2.0, the GNU
    Lesser General Public License, Version 2.1, the GNU Affero General
    Public License, Version 3.0, or any later versions of those
    licenses.

1.13. "Source Code Form"
    means the form of the work preferred for making modifications.

1.14. "You" (or "Your")
    means an individual or a legal entity exercising rights under this
    License. For legal entities, "You" includes any entity that
    controls, is controlled by, or is under common control with You. For
    purposes of this definition, "control" means (a) the power, direct
    or indirect, to cause the direction or management of such entity,
    whether by contract or otherwise, or (b) ownership of more than
    fifty percent (50%) of the outstanding shares or beneficial
    ownership of such entity.

2. License Grants and Conditions
--------------------------------

2.1. Grants

Each Contributor hereby grants You a world-wide, royalty-free,
non-exclusive license:

(a) under intellectual property rights (other than patent or trademark)
    Licensable by such Contributor to use, reproduce, make available,
    modify, display, perform, distribute, and otherwise exploit its
    Contributions, either on an unmodified basis, with Modifications, or
    as part of a Larger Work; and

(b) under Patent Claims of such Contributor to make, use, sell, offer
    for sale, have made, import, and otherwise transfer either its
    Contributions or its Contributor Version.

2.2. Effective Date

The licenses granted in Section 2.1 with respect to any Contribution
become effective for each Contribution on the date the Contributor first
distributes such Contribution.

2.3. Limitations on Grant Scope

The licenses granted in this Section 2 are the only rights granted under
this License. No additional rights or licenses will be implied from the
distribution or licensing of Covered Software under this License.
Notwithstanding Section 2.1(b) above, no patent license is granted by a
Contributor:

(a) for any code that a Contributor has removed from Covered Software;
    or

(b) for infringements caused by: (i) Your and any other third party's
    modifications of Covered Software, or (ii) the combination of its
    Contributions with other software (except as part of its Contributor
    Version); or

(c) under Patent Claims infringed by Covered Software in the absence of
    its Contributions.

This License does not grant any rights in the trademarks, service marks,
or logos of any Contributor (except as may be necessary to comply with
the notice requirements in Section 3.4).

2.4. Subsequent Licenses

No Contributor makes additional grants as a result of Your choice to
distribute the Covered Software under a subsequent version of this
License (see Section 10.2) or under the terms of a Secondary License (if
permitted under the terms of Section 3.3).

2.5. Representation

Each Contributor represents that the Contributor believes its
Contributions are its original creation(s) or it has sufficient rights
to grant the rights to its Contributions conveyed by this License.

2.6. Fair Use

This License is not intended to limit any rights You have under
applicable copyright doctrines of fair use, fair dealing, or other
equivalents.

2.7. Conditions

Sections 3.1, 3.2, 3.3, and 3.4 are conditions of the licenses granted
in Section 2.1.

3. Responsibilities
-------------------

3.1. Distribution of Source Form

All distribution of Covered Software in Source Code Form, including any
Modifications that You create or to which You contribute, must be under
the terms of this License. You must inform recipients that the Source
Code Form of the Covered Software is governed by the terms of this
License, and how they can obtain a copy of this License. You may not
attempt to alter or restrict the recipients' rights in the Source Code
Form.

3.2. Distribution of Executable Form

If You distribute Covered Software in Executable Form then:

(a) such Covered Software must also be made available in Source Code
    Form, as described in Section 3.1, and You must inform recipients of
    the Executable Form how they can obtain a copy of such Source Code
    Form by reasonable means in a timely manner, at a charge no more
    than the cost of distribution to the recipient; and

(b) You may distribute such Executable Form under the terms of this
    License, or sublicense it under different terms, provided that the
    license for the Executable Form does not attempt to limit or alter
    the recipients' rights in the Source Code Form under this License.

3.3. Distribution of a Larger Work

You may create and distribute a Larger Work under terms of Your choice,
provided that You also comply with the requirements of this License for
the Covered Software. If the Larger Work is a combination of Covered
Software with a work governed by one or more Secondary Licenses, and the
Covered Software is not Incompatible With Secondary Licenses, this
License permits You to additionally distribute such Covered Software
under the terms of such Secondary License(s), so that the recipient of
the Larger Work may, at their option, further distribute the Covered
Software under the terms of either this License or such Secondary
License(s).

3.4. Notices

You may not remove or alter the substance of any license notices
(including copyright notices, patent notices, disclaimers of warranty,
or limitations of liability) contained within the Source Code Form of
the Covered Software, except that You may alter any license notices to
the extent required to remedy known factual inaccuracies.

3.5. Application of Additional Terms

You may choose to offer, and to charge a fee for, warranty, support,
indemnity or liability obligations to one or more recipients of Covered
Software. However, You may do so only on Your own behalf, and not on
behalf of any Contributor. You must make it absolutely clear that any
such warranty, support, indemnity, or liability obligation is offered by
You alone, and You hereby agree to indemnify every Contributor for any
liability incurred by such Contributor as a result of warranty, support,
indemnity or liability terms You offer. You may include additional
disclaimers of warranty and limitations of liability specific to any
jurisdiction.

4. Inability to Comply Due to Statute or Regulation
---------------------------------------------------

If it is impossible for You to comply with any of the terms of this
License with respect to some or all of the Covered Software due to
statute, judicial order, or regulation then You must: (a) comply with
the terms of this License to the maximum extent possible; and (b)
describe the limitations and the code they affect. Such description must
be placed in a text file included with all distributions of the Covered
Software under this License. Except to the extent prohibited by statute
or regulation, such description must be sufficiently detailed for a
recipient of ordinary skill to be able to understand it.

5. Termination
--------------

5.1. The rights granted under this License will terminate automatically
if You fail to comply with any of its terms. However, if You become
compliant, then the rights granted under this License from a particular
Contributor are reinstated (a) provisionally, unless and until such
Contributor explicitly and finally terminates Your grants, and (b) on an
ongoing basis, if such Contributor fails to notify You of the
non-compliance by some reasonable means prior to 60 days after You have
come back into compliance. Moreover, Your grants from a particular
Contributor are reinstated on an ongoing basis if such Contributor
notifies You of the non-compliance by some reasonable means, this is the
first time You have received notice of non-compliance with this License
from such Contributor, and You become compliant prior to 30 days after
Your receipt of the notice.

5.2. If You initiate litigation against any entity by asserting a patent
infringement claim (excluding declaratory judgment actions,
counter-claims, and cross-claims) alleging that a Contributor Version
directly or indirectly infringes any patent, then the rights granted to
You by any and all Contributors for the Covered Software under Section
2.1 of this License shall terminate.

5.3. In the event of termination under Sections 5.1 or 5.2 above, all
end user license agreements (excluding distributors and resellers) which
have been validly granted by You or Your distributors under this License
prior to termination shall survive termination.

************************************************************************
*                                                                      *
*  6. Disclaimer of Warranty                                           *
*  -------------------------                                           *
*                                                                      *
*  Covered Software is provided under this License on an "as is"       *
*  basis, without warranty of any kind, either expressed, implied, or  *
*  statutory, including, without limitation, warranties that the       *
*  Covered Software is free of defects, merchantable, fit for a        *
*  particular purpose or non-infringing. The entire risk as to the     *
*  quality and performance of the Covered Software is with You.        *
*  Should any Covered Software prove defective in any respect, You     *
*  (not any Contributor) assume the cost of any necessary servicing,   *
*  repair, or correction. This disclaimer of warranty constitutes an   *
*  essential part of this License. No use of any Covered Software is   *
*  authorized under this License except under this disclaimer.         *
*                                                                      *
************************************************************************

************************************************************************
*                                                                      *
*  7. Limitation of Liability                                          *
*  --------------------------                                          *
*                                                                      *
*  Under no circumstances and under no legal theory, whether tort      *
*  (including negligence), contract, or otherwise, shall any           *
*  Contributor, or anyone who distributes Covered Software as          *
*  permitted above, be liable to You for any direct, indirect,         *
*  special, incidental, or consequential damages of any character      *
*  including, without limitation, damages for lost profits, loss of    *
*  goodwill, work stoppage, computer failure or malfunction, or any    *
*  and all other commercial damages or losses, even if such party      *
*  shall have been informed of the possibility of such damages. This   *
*  limitation of liability shall not apply to liability for death or   *
*  personal injury resulting from such party's negligence to the       *
*  extent applicable law prohibits such limitation. Some               *
*  jurisdictions do not allow the exclusion or limitation of           *
*  incidental or consequential damages, so this exclusion and          *
*  limitation may not apply to You.                                    *
*                                                                      *
************************************************************************

8. Litigation
-------------

Any litigation relating to this License may be brought only in the
courts of a jurisdiction where the defendant maintains its principal
place of business and such litigation shall be governed by laws of that
jurisdiction, without reference to its conflict-of-law provisions.
Nothing in this Section shall prevent a party's ability to bring
cross-claims or counter-claims.

9. Miscellaneous
----------------

This License represents the complete agreement concerning the subject
matter hereof. If any provision of this License is held to be
unenforceable, such provision shall be reformed only to the extent
necessary to make it enforceable. Any law or regulation which provides
that the language of a contract shall be construed against the drafter
shall not be used to construe this License against a Contributor.

10. Versions of the License
---------------------------

10.1. New Versions

Mozilla Foundation is the license steward. Except as provided in Section
10.3, no one other than the license steward has the right to modify or
publish new versions of this License. Each version will be given a
distinguishing version number.

10.2. Effect of New Versions

You may distribute the Covered Software under the terms of the version
of the License under which You originally received the Covered Software,
or under the terms of any subsequent version published by the license
steward.

10.3. Modified Versions

If you create software not governed by this License, and you want to
create a new license for such software, you may create and use a
modified version of this License if you rename the license and remove
any references to the name of the license steward (except to note that
such modified license differs from this License).

10.4. Distributing Source Code Form that is Incompatible With Secondary
Licenses

If You choose to distribute Source Code Form that is Incompatible With
Secondary Licenses under the terms of this version of the License, the
notice described in Exhibit B of this License must be attached.

Exhibit A - Source Code Form License Notice
-------------------------------------------

  This Source Code Form is subject to the terms of the Mozilla Public
  License, v. 2.0. If a copy of the MPL was not distributed with this
  file, You can obtain one at http://mozilla.org/MPL/2.0/.

If it is not possible or desirable to put the notice in a particular
file, then You may include the notice in a location (such as a LICENSE
file in a relevant directory) where a recipient would be likely to look
for such a notice.

You may add additional accurate notices of copyright ownership.

Exhibit B - "Incompatible With Secondary Licenses" Notice
---------------------------------------------------------

  This Source Code Form is "Incompatible With Secondary Licenses", as
  defined by the Mozilla Public License, v. 2.0.
~~~~

### Creative Commons Attribution-ShareAlike 4.0

~~~~text
Creative Commons Attribution-ShareAlike 4.0 International

 Creative Commons Corporation (“Creative Commons”) is not a law firm and does not provide legal services or legal advice. Distribution of Creative Commons public licenses does not create a lawyer-client or other relationship. Creative Commons makes its licenses and related information available on an “as-is” basis. Creative Commons gives no warranties regarding its licenses, any material licensed under their terms and conditions, or any related information. Creative Commons disclaims all liability for damages resulting from their use to the fullest extent possible.

Using Creative Commons Public Licenses

Creative Commons public licenses provide a standard set of terms and conditions that creators and other rights holders may use to share original works of authorship and other material subject to copyright and certain other rights specified in the public license below. The following considerations are for informational purposes only, are not exhaustive, and do not form part of our licenses.

Considerations for licensors: Our public licenses are intended for use by those authorized to give the public permission to use material in ways otherwise restricted by copyright and certain other rights. Our licenses are irrevocable. Licensors should read and understand the terms and conditions of the license they choose before applying it. Licensors should also secure all rights necessary before applying our licenses so that the public can reuse the material as expected. Licensors should clearly mark any material not subject to the license. This includes other CC-licensed material, or material used under an exception or limitation to copyright. More considerations for licensors.

Considerations for the public: By using one of our public licenses, a licensor grants the public permission to use the licensed material under specified terms and conditions. If the licensor’s permission is not necessary for any reason–for example, because of any applicable exception or limitation to copyright–then that use is not regulated by the license. Our licenses grant only permissions under copyright and certain other rights that a licensor has authority to grant. Use of the licensed material may still be restricted for other reasons, including because others have copyright or other rights in the material. A licensor may make special requests, such as asking that all changes be marked or described.

Although not required by our licenses, you are encouraged to respect those requests where reasonable. More considerations for the public.

Creative Commons Attribution-ShareAlike 4.0 International Public License

By exercising the Licensed Rights (defined below), You accept and agree to be bound by the terms and conditions of this Creative Commons Attribution-ShareAlike 4.0 International Public License ("Public License"). To the extent this Public License may be interpreted as a contract, You are granted the Licensed Rights in consideration of Your acceptance of these terms and conditions, and the Licensor grants You such rights in consideration of benefits the Licensor receives from making the Licensed Material available under these terms and conditions.

Section 1 – Definitions.

     a.	Adapted Material means material subject to Copyright and Similar Rights that is derived from or based upon the Licensed Material and in which the Licensed Material is translated, altered, arranged, transformed, or otherwise modified in a manner requiring permission under the Copyright and Similar Rights held by the Licensor. For purposes of this Public License, where the Licensed Material is a musical work, performance, or sound recording, Adapted Material is always produced where the Licensed Material is synched in timed relation with a moving image.

     b.	Adapter's License means the license You apply to Your Copyright and Similar Rights in Your contributions to Adapted Material in accordance with the terms and conditions of this Public License.

     c.	BY-SA Compatible License means a license listed at creativecommons.org/compatiblelicenses, approved by Creative Commons as essentially the equivalent of this Public License.

     d.	Copyright and Similar Rights means copyright and/or similar rights closely related to copyright including, without limitation, performance, broadcast, sound recording, and Sui Generis Database Rights, without regard to how the rights are labeled or categorized. For purposes of this Public License, the rights specified in Section 2(b)(1)-(2) are not Copyright and Similar Rights.

     e.	Effective Technological Measures means those measures that, in the absence of proper authority, may not be circumvented under laws fulfilling obligations under Article 11 of the WIPO Copyright Treaty adopted on December 20, 1996, and/or similar international agreements.

     f.	Exceptions and Limitations means fair use, fair dealing, and/or any other exception or limitation to Copyright and Similar Rights that applies to Your use of the Licensed Material.

     g.	License Elements means the license attributes listed in the name of a Creative Commons Public License. The License Elements of this Public License are Attribution and ShareAlike.

     h.	Licensed Material means the artistic or literary work, database, or other material to which the Licensor applied this Public License.

     i.	Licensed Rights means the rights granted to You subject to the terms and conditions of this Public License, which are limited to all Copyright and Similar Rights that apply to Your use of the Licensed Material and that the Licensor has authority to license.

     j.	Licensor means the individual(s) or entity(ies) granting rights under this Public License.

     k.	Share means to provide material to the public by any means or process that requires permission under the Licensed Rights, such as reproduction, public display, public performance, distribution, dissemination, communication, or importation, and to make material available to the public including in ways that members of the public may access the material from a place and at a time individually chosen by them.

     l.	Sui Generis Database Rights means rights other than copyright resulting from Directive 96/9/EC of the European Parliament and of the Council of 11 March 1996 on the legal protection of databases, as amended and/or succeeded, as well as other essentially equivalent rights anywhere in the world.

     m.	You means the individual or entity exercising the Licensed Rights under this Public License. Your has a corresponding meaning.

Section 2 – Scope.

     a.	License grant.

          1. Subject to the terms and conditions of this Public License, the Licensor hereby grants You a worldwide, royalty-free, non-sublicensable, non-exclusive, irrevocable license to exercise the Licensed Rights in the Licensed Material to:

               A. reproduce and Share the Licensed Material, in whole or in part; and

               B. produce, reproduce, and Share Adapted Material.

          2. Exceptions and Limitations. For the avoidance of doubt, where Exceptions and Limitations apply to Your use, this Public License does not apply, and You do not need to comply with its terms and conditions.

          3. Term. The term of this Public License is specified in Section 6(a).

          4. Media and formats; technical modifications allowed. The Licensor authorizes You to exercise the Licensed Rights in all media and formats whether now known or hereafter created, and to make technical modifications necessary to do so. The Licensor waives and/or agrees not to assert any right or authority to forbid You from making technical modifications necessary to exercise the Licensed Rights, including technical modifications necessary to circumvent Effective Technological Measures. For purposes of this Public License, simply making modifications authorized by this Section 2(a)(4) never produces Adapted Material.

          5. Downstream recipients.

               A. Offer from the Licensor – Licensed Material. Every recipient of the Licensed Material automatically receives an offer from the Licensor to exercise the Licensed Rights under the terms and conditions of this Public License.

               B. Additional offer from the Licensor – Adapted Material. Every recipient of Adapted Material from You automatically receives an offer from the Licensor to exercise the Licensed Rights in the Adapted Material under the conditions of the Adapter’s License You apply.

               C. No downstream restrictions. You may not offer or impose any additional or different terms or conditions on, or apply any Effective Technological Measures to, the Licensed Material if doing so restricts exercise of the Licensed Rights by any recipient of the Licensed Material.

          6. No endorsement. Nothing in this Public License constitutes or may be construed as permission to assert or imply that You are, or that Your use of the Licensed Material is, connected with, or sponsored, endorsed, or granted official status by, the Licensor or others designated to receive attribution as provided in Section 3(a)(1)(A)(i).

     b.	Other rights.

          1. Moral rights, such as the right of integrity, are not licensed under this Public License, nor are publicity, privacy, and/or other similar personality rights; however, to the extent possible, the Licensor waives and/or agrees not to assert any such rights held by the Licensor to the limited extent necessary to allow You to exercise the Licensed Rights, but not otherwise.

          2. Patent and trademark rights are not licensed under this Public License.

          3. To the extent possible, the Licensor waives any right to collect royalties from You for the exercise of the Licensed Rights, whether directly or through a collecting society under any voluntary or waivable statutory or compulsory licensing scheme. In all other cases the Licensor expressly reserves any right to collect such royalties.

Section 3 – License Conditions.

Your exercise of the Licensed Rights is expressly made subject to the following conditions.

     a.	Attribution.

          1. If You Share the Licensed Material (including in modified form), You must:

               A. retain the following if it is supplied by the Licensor with the Licensed Material:

                    i.	identification of the creator(s) of the Licensed Material and any others designated to receive attribution, in any reasonable manner requested by the Licensor (including by pseudonym if designated);

                    ii.	a copyright notice;

                    iii. a notice that refers to this Public License;

                    iv.	a notice that refers to the disclaimer of warranties;

                    v.	a URI or hyperlink to the Licensed Material to the extent reasonably practicable;

               B. indicate if You modified the Licensed Material and retain an indication of any previous modifications; and

               C. indicate the Licensed Material is licensed under this Public License, and include the text of, or the URI or hyperlink to, this Public License.

          2. You may satisfy the conditions in Section 3(a)(1) in any reasonable manner based on the medium, means, and context in which You Share the Licensed Material. For example, it may be reasonable to satisfy the conditions by providing a URI or hyperlink to a resource that includes the required information.

          3. If requested by the Licensor, You must remove any of the information required by Section 3(a)(1)(A) to the extent reasonably practicable.

     b.	ShareAlike.In addition to the conditions in Section 3(a), if You Share Adapted Material You produce, the following conditions also apply.

          1. The Adapter’s License You apply must be a Creative Commons license with the same License Elements, this version or later, or a BY-SA Compatible License.

          2. You must include the text of, or the URI or hyperlink to, the Adapter's License You apply. You may satisfy this condition in any reasonable manner based on the medium, means, and context in which You Share Adapted Material.

          3. You may not offer or impose any additional or different terms or conditions on, or apply any Effective Technological Measures to, Adapted Material that restrict exercise of the rights granted under the Adapter's License You apply.

Section 4 – Sui Generis Database Rights.

Where the Licensed Rights include Sui Generis Database Rights that apply to Your use of the Licensed Material:

     a.	for the avoidance of doubt, Section 2(a)(1) grants You the right to extract, reuse, reproduce, and Share all or a substantial portion of the contents of the database;

     b.	if You include all or a substantial portion of the database contents in a database in which You have Sui Generis Database Rights, then the database in which You have Sui Generis Database Rights (but not its individual contents) is Adapted Material, including for purposes of Section 3(b); and

     c.	You must comply with the conditions in Section 3(a) if You Share all or a substantial portion of the contents of the database.
For the avoidance of doubt, this Section 4 supplements and does not replace Your obligations under this Public License where the Licensed Rights include other Copyright and Similar Rights.

Section 5 – Disclaimer of Warranties and Limitation of Liability.

     a.	Unless otherwise separately undertaken by the Licensor, to the extent possible, the Licensor offers the Licensed Material as-is and as-available, and makes no representations or warranties of any kind concerning the Licensed Material, whether express, implied, statutory, or other. This includes, without limitation, warranties of title, merchantability, fitness for a particular purpose, non-infringement, absence of latent or other defects, accuracy, or the presence or absence of errors, whether or not known or discoverable. Where disclaimers of warranties are not allowed in full or in part, this disclaimer may not apply to You.

     b.	To the extent possible, in no event will the Licensor be liable to You on any legal theory (including, without limitation, negligence) or otherwise for any direct, special, indirect, incidental, consequential, punitive, exemplary, or other losses, costs, expenses, or damages arising out of this Public License or use of the Licensed Material, even if the Licensor has been advised of the possibility of such losses, costs, expenses, or damages. Where a limitation of liability is not allowed in full or in part, this limitation may not apply to You.

     c.	The disclaimer of warranties and limitation of liability provided above shall be interpreted in a manner that, to the extent possible, most closely approximates an absolute disclaimer and waiver of all liability.

Section 6 – Term and Termination.

     a.	This Public License applies for the term of the Copyright and Similar Rights licensed here. However, if You fail to comply with this Public License, then Your rights under this Public License terminate automatically.

     b.	Where Your right to use the Licensed Material has terminated under Section 6(a), it reinstates:

          1. automatically as of the date the violation is cured, provided it is cured within 30 days of Your discovery of the violation; or

          2. upon express reinstatement by the Licensor.

     c.	For the avoidance of doubt, this Section 6(b) does not affect any right the Licensor may have to seek remedies for Your violations of this Public License.

     d.	For the avoidance of doubt, the Licensor may also offer the Licensed Material under separate terms or conditions or stop distributing the Licensed Material at any time; however, doing so will not terminate this Public License.

     e.	Sections 1, 5, 6, 7, and 8 survive termination of this Public License.

Section 7 – Other Terms and Conditions.

     a.	The Licensor shall not be bound by any additional or different terms or conditions communicated by You unless expressly agreed.

     b.	Any arrangements, understandings, or agreements regarding the Licensed Material not stated herein are separate from and independent of the terms and conditions of this Public License.

Section 8 – Interpretation.

     a.	For the avoidance of doubt, this Public License does not, and shall not be interpreted to, reduce, limit, restrict, or impose conditions on any use of the Licensed Material that could lawfully be made without permission under this Public License.

     b.	To the extent possible, if any provision of this Public License is deemed unenforceable, it shall be automatically reformed to the minimum extent necessary to make it enforceable. If the provision cannot be reformed, it shall be severed from this Public License without affecting the enforceability of the remaining terms and conditions.

     c.	No term or condition of this Public License will be waived and no failure to comply consented to unless expressly agreed to by the Licensor.

     d.	Nothing in this Public License constitutes or may be interpreted as a limitation upon, or waiver of, any privileges and immunities that apply to the Licensor or You, including from the legal processes of any jurisdiction or authority.

Creative Commons is not a party to its public licenses. Notwithstanding, Creative Commons may elect to apply one of its public licenses to material it publishes and in those instances will be considered the “Licensor.” Except for the limited purpose of indicating that material is shared under a Creative Commons public license or as otherwise permitted by the Creative Commons policies published at creativecommons.org/policies, Creative Commons does not authorize the use of the trademark “Creative Commons” or any other trademark or logo of Creative Commons without its prior written consent including, without limitation, in connection with any unauthorized modifications to any of its public licenses or any other arrangements, understandings, or agreements concerning use of licensed material. For the avoidance of doubt, this paragraph does not form part of the public licenses.

Creative Commons may be contacted at creativecommons.org.
~~~~
