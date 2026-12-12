"""CPU run 0 for an isolated bond or angle contribution in system 27589."""

import molpy
from atomiverse import (
    AngleClass2,
    BondClass2,
    MD,
    NeighborList,
    VelocityVerlet,
    forcefield,
)


def single_point(data, case):
    frame = molpy.io.read_lammps_data(data)
    frame.meta["units_style"] = "real"
    inventory = molpy.Frame()
    text = frame.meta["lammps_coeffs_text"]
    inventory.meta["lammps_coeffs_text"] = text[: text.index("Dihedral Coeffs")]
    ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
        inventory,
        units="real",
        cutoff=9.5,
        special_lj=(0, 0, 1),
        special_coul=(0, 0, 1),
        tail=True,
    )
    disabled = {
        "bond": (),
        "angle": (),
        "quartic": ("bb_m", "ba_n1", "ba_n2"),
        "bb": ("k2", "k3", "k4", "ba_n1", "ba_n2"),
        "ba": ("k2", "k3", "k4", "bb_m"),
        "quartic_bb": ("ba_n1", "ba_n2"),
        "quartic_ba": ("bb_m",),
    }[case]
    for row in ff.get_style("angle", "class2").get_types():
        if disabled:
            row.set(**dict.fromkeys(disabled, 0.0))
    system = forcefield.compile(
        ff,
        frame,
        units="real",
        kspace_accuracy=1e-4,
        kspace_order=5,
        kspace_alpha=0.27389933,
        kspace_mesh=(20, 20, 20),
    )
    kind = BondClass2 if case == "bond" else AngleClass2
    (evaluator,) = [term for term in system.evaluators if isinstance(term, kind)]
    md = MD(units="real")
    md.set_neighbor(NeighborList(system.cutoff, 3.0))
    md.set_integrator(VelocityVerlet(2.0))
    md.set_evaluator(evaluator)
    md.run(system.frame, 0)
    return system.frame
