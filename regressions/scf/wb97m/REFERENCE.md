# Molecular ωB97M without VV10

The external reference is PySCF 2.15.1 with LibXC 7.2.2. Run from the repository root.

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python -B tools/pyscf_oracle/pin_wb97m_python.py \
  --systems water,water-cation --basis def2-tzvppd --xc wb97m-v --nlc 0 \
  --grid-level 3 --grid-response
```

The input uses the Bohr geometry in `tools/pyscf_oracle/pins/gaussian_complete_water.json`
and spherical orbitals. PySCF's `dft/rks.py` and `dft/uks.py` implement
`get_veff` with 15% full exchange and 85% long-range exchange at ω = 0.3 Bohr⁻¹.
Setting `nlc=0` disables VV10. No dispersion correction is added.
The first solve starts from MINAO. The second refines its density before
`grad/rks.py` or `grad/uks.py` evaluates the full moving-grid response.
The script checks the gradients against `pins/wb97m_gradient.h` and prints
their negatives in atom order without projecting translations.

```jsonl
{"pyscf": "2.15.1", "libxc": "7.2.2", "system": "water", "geometry_bohr": [["O", [0.0, 0.0, 0.0]], ["H", [1.41, 1.09, -0.22]], ["H", [-1.28, 1.13, 0.62]]], "charge": 0, "spin": 0, "nao": 74, "basis": "def2-tzvppd", "cart": false, "xc": "wb97m-v", "do_nlc": false, "disp": null, "omega_alpha_hybrid": [0.3, 1.0, 0.15000000000000002], "grid_level": 3, "alignment": 1, "sort_grids": false, "small_rho_cutoff": 0, "grid_points": 33698, "grid_response": true, "runs": [{"energy_ha": -76.47872177441494, "iterations": 11, "conv_tol": 1e-11, "conv_tol_grad": 1e-07, "max_cycle": 100}, {"energy_ha": -76.47872177441539, "iterations": 1, "conv_tol": 1e-12, "conv_tol_grad": 1e-08, "max_cycle": 150}], "forces_ha_bohr": [[-0.00873623800780332, 0.0003810423525276718, 0.002776376315548612], [0.010433974658631051, 0.0033320099652822677, -0.002566469768636448], [-0.0016977366508295066, -0.0037130523178208197, -0.00020990654691577237]]}
{"pyscf": "2.15.1", "libxc": "7.2.2", "system": "water-cation", "geometry_bohr": [["O", [0.0, 0.0, 0.0]], ["H", [1.41, 1.09, -0.22]], ["H", [-1.28, 1.13, 0.62]]], "charge": 1, "spin": 1, "nao": 74, "basis": "def2-tzvppd", "cart": false, "xc": "wb97m-v", "do_nlc": false, "disp": null, "omega_alpha_hybrid": [0.3, 1.0, 0.15000000000000002], "grid_level": 3, "alignment": 1, "sort_grids": false, "small_rho_cutoff": 0, "grid_points": 33698, "grid_response": true, "runs": [{"energy_ha": -76.00808455990841, "iterations": 11, "conv_tol": 1e-11, "conv_tol_grad": 1e-07, "max_cycle": 100}, {"energy_ha": -76.00808455990848, "iterations": 30, "conv_tol": 1e-12, "conv_tol_grad": 1e-08, "max_cycle": 150}], "forces_ha_bohr": [[-0.011186533688261141, -0.03674205025313526, -0.0038259130773455885], [0.047027757598333775, 0.02148194316073404, -0.0102864709864528], [-0.03584122391006184, 0.015260107092377018, 0.014112384063795225]]}
```

Compare the public RKS and UKS totals within 1e-6 Ha and each force component
within 3e-6 Ha/Bohr. The raw force sum along each axis must be within
1e-9 Ha/Bohr of zero. The live `{rks,uks}.wb97m.def2tzvppd.{energy,forces}`
benchmarks independently require 1e-8 Ha and 1e-6 Ha/Bohr against fresh
PySCF solves. Both use level-3 quadrature. Atomiverse drops points with
absolute Becke weights at most 1e-30, retaining 33,671 of 33,698 water points.
