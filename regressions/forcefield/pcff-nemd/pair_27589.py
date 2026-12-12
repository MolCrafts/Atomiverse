"""Archived public-API CPU single point for the four 27589 pair replays."""

import molpy
from atomiverse import MD, NeighborList, VelocityVerlet, forcefield


def single_point(data, *, cutoff=9.5, tail=True, zero_epsilon=False):
    """Return the evaluated molpy Frame with file tags, forces, energy and virial."""
    frame = molpy.io.read_lammps_data(data)
    frame.meta["units_style"] = "real"
    inventory = molpy.Frame()
    # Read only pair coefficients, while retaining every bond in the run Frame.
    coeffs = frame.meta["lammps_coeffs_text"]
    pair_start = coeffs.index("Pair Coeffs")
    pair_end = coeffs.index("Bond Coeffs", pair_start)
    inventory.meta["lammps_coeffs_text"] = coeffs[pair_start:pair_end]
    ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
        inventory,
        units="real",
        cutoff=cutoff,
        special_lj=(0, 0, 1),
        special_coul=(0, 0, 1),
        tail=tail,
    )
    if zero_epsilon:
        for row in ff.get_style("pair", "lj/class2").get_types():
            row.set(epsilon=0.0)

    system = forcefield.compile(
        ff,
        frame,
        units="real",
        kspace_accuracy=1e-4,
        kspace_order=5,
        kspace_mesh=(20, 20, 20),
        kspace_alpha=0.27389933,
    )
    md = MD(units="real")
    md.set_neighbor(NeighborList(system.cutoff, 3.0))
    md.set_integrator(VelocityVerlet(2.0))
    for evaluator in system.evaluators:
        md.set_evaluator(evaluator)
    md.run(system.frame, 0)
    return system.frame
