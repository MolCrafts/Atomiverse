"""Evaluate the primary torsion and its five cross groups through public CPU MD."""

import molpy
from atomiverse import DihedralClass2, MD, NeighborList, VelocityVerlet, forcefield

AMPLITUDES = {
    "primary": ("k1", "k2", "k3"),
    "mbt": ("mbt_a1", "mbt_a2", "mbt_a3"),
    "ebt": ("ebt_b1", "ebt_b2", "ebt_b3", "ebt_c1", "ebt_c2", "ebt_c3"),
    "at": ("at_d1", "at_d2", "at_d3", "at_e1", "at_e2", "at_e3"),
    "aat": ("aat_m",),
    "bb13": ("bb13_n",),
}


def single_point(data, case):
    if case not in {"full", *AMPLITUDES}:
        raise ValueError(f"unknown dihedral case {case!r}")
    frame = molpy.io.read_lammps_data(data)
    frame.meta["units_style"] = "real"
    inventory = molpy.Frame()
    text = frame.meta["lammps_coeffs_text"]
    inventory.meta["lammps_coeffs_text"] = text.partition("Improper Coeffs")[0]
    ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
        inventory, units="real", cutoff=9.5, special_lj=(0, 0, 1),
        special_coul=(0, 0, 1), tail=True,
    )
    if case != "full":
        zero = {field: 0.0 for name, fields in AMPLITUDES.items()
                if name != case for field in fields}
        for row in ff.get_style("dihedral", "class2").get_types():
            row.set(**zero)
    system = forcefield.compile(
        ff, frame, units="real", kspace_accuracy=1e-4, kspace_order=5,
        kspace_alpha=0.27389933, kspace_mesh=(20, 20, 20),
    )
    (torsion,) = [t for t in system.evaluators if isinstance(t, DihedralClass2)]
    md = MD(units="real")
    md.set_neighbor(NeighborList(system.cutoff, 3.0))
    md.set_integrator(VelocityVerlet(2.0))
    md.set_evaluator(torsion)
    md.run(system.frame, 0)
    return system.frame
