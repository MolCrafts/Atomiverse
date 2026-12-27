"""Run isolated class2 dimers through the public search."""

import atomiverse as av
import molpy
import numpy as np


def dimers(count, r, sign):
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(
            axis,
            np.tile([-r / 2, r / 2], count)
            if axis == "x"
            else np.repeat(np.arange(count, dtype=float) * 4, 2),
        )
        atoms.insert(
            "v" + axis, np.tile([-1.0, 1.0], count) * (sign if axis == "x" else 0)
        )
    atoms.insert("mass", np.ones(2 * count))
    atoms.insert("type_id", np.ones(2 * count, dtype=np.uint32))
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(0, 2 * count, 2, dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, 2 * count, 2, dtype=np.uint32))
    bonds.insert("type_id", np.ones(count, dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    frame["bonds"] = bonds
    return frame


def search(k, d, timestep=0.00002, **options):
    local = av.Minimize(units="metal")
    local.set_optimizer(av.LBFGS(memory=5, alpha0=1.0, max_ls=40))
    local.add_criterion(av.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
    local.set_evaluator(av.BondClass2([av.BondClass2Coeff(1, 1.0, 18.0, -32.0, 15.0)]))
    return av.MinimaHopping(local, timestep, k, d, **options)


if __name__ == "__main__":
    for signs in ([1], [1, 1], [1, 1, -1]):
        s = search(1.8, 0.99)
        f = dimers(1, 1, 0)
        s.run(f, len(signs), [dimers(1, 1, sign) for sign in signs])
        print(
            s.outcome,
            s.current_energy,
            s.last_trial_energy,
            s.escape_energy,
            s.threshold,
        )
