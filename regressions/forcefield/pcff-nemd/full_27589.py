"""CPU run 0 from the complete 27589 coefficient inventory."""

from pathlib import Path

import molpy
from atomiverse import ImproperClass2, MD, NeighborList, VelocityVerlet, forcefield


def single_point(data, case="full"):
    """Run all six evaluators, or just the requested improper contribution."""
    frame = molpy.io.read_lammps_data(Path(data))
    frame.meta["units_style"] = "real"
    ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
        frame, units="real", cutoff=9.5, special_lj=(0, 0, 1),
        special_coul=(0, 0, 1), tail=True,
    )
    if case not in {"full", "improper", "wilson", "aa"}:
        raise ValueError(f"unknown single-point case {case!r}")
    if case in {"wilson", "aa"}:
        zero = {"k": 0.0} if case == "aa" else dict(aa_k1=0.0, aa_k2=0.0, aa_k3=0.0)
        for row in ff.get_style("improper", "class2").get_types():
            row.set(**zero)
    system = forcefield.compile(
        ff, frame, units="real", kspace_accuracy=1e-4, kspace_order=5,
        kspace_alpha=0.27389933, kspace_mesh=(20, 20, 20),
    )
    md = MD(units="real")
    md.set_neighbor(NeighborList(system.cutoff, 3.0))
    md.set_integrator(VelocityVerlet(2.0))
    for term in system.evaluators:
        if case == "full" or isinstance(term, ImproperClass2):
            md.set_evaluator(term)
    md.run(system.frame, 0)
    return system.frame
