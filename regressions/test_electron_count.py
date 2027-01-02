"""The integral of the molecular density and its stockholder populations count the electrons."""

import atomiverse as atv
import molpy.io
import numpy as np
from catalog import cases
from model import Case
from systems import hydrogen


class DensityCube(Case):
    name = "density-cube"
    needs = ("ATV_BUILD_HF",)


@cases("row", [DensityCube()])
def test_electron_count(row, check, tmp_path):
    frame = hydrogen().frame()
    method = atv.scf.RHF("STO-3G")
    assert method.calc_energy(frame).converged
    # At least 7.55 Bohr to the boundary for the most diffuse H primitive
    # (0.16885540 Bohr^-2). At most 0.19 Bohr per step resolves the tightest
    # product (6.85 Bohr^-2). Gaussian tail and quadrature errors are below 1e-8 e.
    grid = method.density_grid(frame, (82, 82, 88), padding=4.0)
    rho = grid.rho
    bohr_per_angstrom = 1.8897261245650618
    voxel = np.prod(np.asarray(grid.lengths) * bohr_per_angstrom / rho.shape)  # Bohr^3
    check("electrons", abs(rho.sum() * voxel - 2), 1e-8, "e")
    charges = atv.scf.hirshfeld_charge(frame, rho, grid.origin, grid.lengths, beta=[0, 1])
    check("net_charge", abs(charges.sum()), 1e-8, "e")

    path = tmp_path / "h2.cube"
    grid.write_cube(path)
    cube = molpy.io.read_cube(path)
    values = cube["grid"]["density"]
    # Each sample is rounded to six significant digits (at most 5e-6 relative).
    volume = cube.box.volume() * bohr_per_angstrom**3  # Bohr^3
    check("cube_electrons", abs(values.mean() * volume - 2), 1e-5 + 1e-8, "e")
